import test from 'node:test';
import assert from 'node:assert/strict';
import {
  Tree, parseNewick, robinsonFoulds, allTopologies, randomTree, mulberry32, neighbourJoining, upgma, upgmaTree,
  pairDistance, countMatrix, distanceMatrix, Alignment, parseAlignment, toSVG, toText,
} from '../src/index.js';

const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, (msg ?? '') + ' ' + a + ' vs ' + b);

test('Newick handles quotes, comments, supports, exponents and root dissolution', () => {
  const t = Tree.fromNewick("(('it''s (odd)':1e-1,B_2:0.2)95:0.3[note [nested]],(C:0.1,D:0.4):0.2);");
  assert.deepEqual(t.leafNames().sort(), ['B_2', 'C', 'D', "it's (odd)"]);
  assert.equal(t.edges.length, 5); // the two way root is gone and its branches are merged
  const [mid] = t.internalEdges();
  near(t.edges[mid].len, 0.5, 1e-12);
  assert.equal(t.edges[mid].support, 95);
  const back = Tree.fromNewick(t.toNewick());
  assert.equal(robinsonFoulds(t, back).distance, 0);
  near(robinsonFoulds(t, back).branchScore, 0, 1e-9);
  for (const bad of ['(A,B)', '(A,B;', '(A:x,B);', '(A,,B);', "('A,B);", '(A,B); x', '(A[,B);']) {
    assert.throws(() => parseNewick(bad), SyntaxError, bad);
  }
  assert.throws(() => Tree.fromNewick('(A,B,A);'), /duplicate/);
  assert.throws(() => Tree.fromNewick('(A,(A,B));'), /duplicate/);
});

test('Newick round trips random trees with patristic distances intact', () => {
  const rng = mulberry32(1);
  for (let n = 2; n < 30; n++) {
    const t = randomTree(n, rng);
    assert.equal(t.edges.length, 2 * n - 3);
    const [x, y] = [t.patristic(), Tree.fromNewick(t.toNewick({ digits: 12 })).patristic()];
    assert.deepEqual(x.taxa, y.taxa);
    x.D.forEach((row, i) => row.forEach((d, j) => near(d, y.D[i][j], 1e-9)));
  }
});

test('topology enumeration yields (2n - 5)!! distinct trees', () => {
  for (const [n, count] of [[3, 1], [4, 3], [5, 15], [6, 105], [7, 945]]) {
    const keys = new Set();
    for (const t of allTopologies([...'ABCDEFG'].slice(0, n))) keys.add([...t.splits().keys()].sort().join());
    assert.equal(keys.size, count);
  }
});

test('one NNI changes exactly one split, and undoing it restores the tree', () => {
  const t = randomTree(12, mulberry32(3));
  for (const e of t.internalEdges()) {
    const u = t.clone();
    const { a, b } = u.edges[e];
    const f = u.adj[a].find((x) => x !== e);
    const g = u.adj[b].find((x) => x !== e);
    u.swapSubtrees(e, f, g);
    assert.equal(robinsonFoulds(t, u).distance, 2);
    u.swapSubtrees(e, g, f);
    assert.equal(robinsonFoulds(t, u).distance, 0);
  }
});

test('midpoint root sits halfway along the diameter', () => {
  const rng = mulberry32(5);
  for (let i = 0; i < 40; i++) {
    const t = randomTree(3 + i % 15, rng);
    const depth = (n) => n.len + (n.children.length ? Math.max(...n.children.map(depth)) : 0);
    const root = t.midpointRoot();
    const diameter = Math.max(...t.patristic().D.map((r) => Math.max(...r)));
    for (const c of root.children) near(depth(c), diameter / 2, 1e-9);
  }
});

test('NJ and BIONJ recover any additive tree exactly', () => {
  const rng = mulberry32(8);
  for (let i = 0; i < 40; i++) {
    const t = randomTree(4 + i % 20, rng);
    for (const bionj of [false, true]) {
      const r = robinsonFoulds(t, neighbourJoining(t.patristic(), { bionj }));
      assert.equal(r.distance, 0);
      near(r.branchScore, 0, 1e-9);
    }
  }
});

test('UPGMA recovers clock trees and is always ultrametric', () => {
  const rng = mulberry32(9);
  const clock = randomTree(15, rng, { clock: true });
  near(robinsonFoulds(clock, upgmaTree(clock.patristic())).branchScore, 0, 1e-9);
  const depths = [];
  const walk = (n, d) => (n.children.length ? n.children.forEach((c) => walk(c, d + c.len)) : depths.push(d));
  walk(upgma(randomTree(15, rng).patristic()), 0);
  depths.forEach((d) => near(d, depths[0], 1e-9));
});

test('distance formulas match hand worked values and flag saturation', () => {
  const x = 'A'.repeat(100);
  const y = 'G'.repeat(10) + 'C'.repeat(5) + 'A'.repeat(85); // P = 0.10, V = 0.05
  const F = countMatrix(new Alignment([{ name: 'x', seq: x }, { name: 'y', seq: y }]), 0, 1);
  near(pairDistance(F, 'p'), 0.15, 1e-12);
  near(pairDistance(F, 'jc'), -0.75 * Math.log(0.8), 1e-12);
  near(pairDistance(F, 'k80'), -0.5 * Math.log(0.75) - 0.25 * Math.log(0.9), 1e-12);
  const far = new Alignment([{ name: 'x', seq: 'AAAA' }, { name: 'y', seq: 'CCCC' }, { name: 'z', seq: 'AAAC' }]);
  const dm = distanceMatrix(far, 'jc');
  assert.ok(dm.saturated > 0 && dm.D.flatMap((r) => [...r]).every(Number.isFinite));
});

test('alignment parsing, pattern compression and ambiguity', () => {
  const fa = parseAlignment('>a first\nACGT\nAC\n>b\nACGTRN\n');
  const ph = parseAlignment('2 6\na ACG\nb ACG\nTAC\nTRN\n');
  assert.deepEqual(fa.seqs, ph.seqs);
  const aln = parseAlignment('>a\nAAAACC\n>b\nAAAAGG\n');
  assert.equal(aln.patternCount, 2);
  assert.deepEqual([...aln.weights], [4, 2]);
  const f = aln.baseFrequencies();
  near(f[0], 8 / 12, 1e-3);
  for (const bad of ['', '>a\nAC\n>b\nA\n', '>a\nAZ\n>b\nAC\n', '>a\nAC\n>a\nAC\n', '2 5\na ACG\nb ACG\n']) {
    assert.throws(() => parseAlignment(bad));
  }
});

test('drawings contain every taxon and escape markup', () => {
  const t = Tree.fromNewick("('a<b':0.1,B:0.2,(C:0.1,D:0.1)88:0.3);");
  const svg = toSVG(t.midpointRoot());
  assert.match(svg, /a&lt;b/);
  assert.match(svg, />88</);
  const text = toText(t.midpointRoot());
  for (const n of ['a<b', 'B', 'C', 'D', '88']) assert.ok(text.includes(n), n);
});
