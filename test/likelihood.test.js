import test from 'node:test';
import assert from 'node:assert/strict';
import {
  Model, Likelihood, discreteGamma, gammaP, jacobiEigen, randomTree, mulberry32, simulateAlignment, Alignment,
  Tree, allTopologies, fitchScore, sankoffScore, maximiseLength, evaluateNNI, nniSearch, fitParameters, inferML,
  selectModel, bootstrap, annotateSupport, majorityConsensus, splitFrequencies, robinsonFoulds, resample,
  neighbourJoining, distanceMatrix, brentMax,
} from '../src/index.js';

const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, (msg ?? '') + ' ' + a + ' vs ' + b);
const freqs = [0.35, 0.15, 0.2, 0.3];
const RICH = new Model('GTR+I+G4', { freqs, rates: [1.2, 4, 0.6, 0.9, 5, 1], alpha: 0.6, pinv: 0.2 });

/** The definition of the likelihood: sum over every assignment of states to internal nodes. */
function bruteLikelihood(tree, aln, model) {
  const inner = tree.names.map((_, i) => i).filter((i) => !tree.isLeaf(i));
  const root = inner[0] ?? 0;
  const order = tree.preorder(root).slice(1);
  const rows = tree.names.map((n, i) => (tree.isLeaf(i) ? aln.row(n) : null));
  let total = 0;
  for (let p = 0; p < aln.patternCount; p++) {
    let site = 0;
    for (const c of model.cats) {
      const P = tree.edges.map((e) => model.transition(c.rate * e.len));
      for (let code = 0; code < 4 ** tree.names.length; code++) {
        const s = tree.names.map((_, i) => (code >> (2 * i)) & 3);
        if (rows.some((r, i) => r && !(r[p] >> s[i] & 1))) continue;
        let x = c.weight * model.freqs[s[root]];
        for (const { node, edge } of order) x *= P[edge][4 * s[tree.other(edge, node)] + s[node]];
        site += x;
      }
    }
    total += aln.weights[p] * Math.log(site);
  }
  return total;
}

test('Jacobi eigenvectors reconstruct the matrix', () => {
  const M = [[4, 1, 2, 0], [1, 3, 0, 1], [2, 0, 1, 5], [0, 1, 5, 2]];
  const { values, vectors: V } = jacobiEigen(M);
  M.forEach((r, i) => r.forEach((x, j) => near(values.reduce((s, l, k) => s + l * V[i][k] * V[j][k], 0), x, 1e-12)));
});

test('incomplete gamma and discrete gamma rates', () => {
  near(gammaP(1, 2), 1 - Math.exp(-2), 1e-14);
  near(gammaP(3, 7), 1 - Math.exp(-7) * (1 + 7 + 24.5), 1e-13);
  // Yang (1994) table values for alpha 0.5 and four categories
  [0.0334, 0.2519, 0.8203, 2.8944].forEach((r, i) => near(discreteGamma(0.5, 4)[i], r, 1e-4));
  for (const a of [0.02, 0.3, 1, 7, 100]) {
    const r = discreteGamma(a, 6);
    near(r.reduce((x, y) => x + y, 0) / 6, 1, 1e-8);
    for (let i = 1; i < 6; i++) assert.ok(r[i] >= r[i - 1]);
  }
});

test('transition matrices: closed form, semigroup, stationarity, reversibility, unit rate', () => {
  const jc = new Model('JC').transition(0.3);
  near(jc[0], 0.25 + 0.75 * Math.exp(-0.4), 1e-14);
  near(jc[1], 0.25 - 0.25 * Math.exp(-0.4), 1e-14);
  const [P, R, S] = [0.2, 0.5, 0.7].map((t) => RICH.transition(t));
  for (let i = 0; i < 4; i++) {
    near(P.slice(4 * i, 4 * i + 4).reduce((a, b) => a + b, 0), 1, 1e-13);
    for (let j = 0; j < 4; j++) {
      near([0, 1, 2, 3].reduce((s, k) => s + P[4 * i + k] * R[4 * k + j], 0), S[4 * i + j], 1e-13);
      near(freqs[i] * P[4 * i + j], freqs[j] * P[4 * j + i], 1e-13);
    }
  }
  near(-freqs.reduce((s, f, i) => s + f * RICH.Q[i][i], 0), 1, 1e-13);
  near(RICH.cats.reduce((s, c) => s + c.rate * c.weight, 0), 1, 1e-8);
});

test('pruning equals the sum over all ancestral states', () => {
  const rng = mulberry32(2);
  for (const model of [new Model('JC'), new Model('HKY', { freqs, kappa: 3 }), RICH]) {
    for (const n of [2, 3, 4, 5]) {
      const t = randomTree(n, rng);
      const sim = simulateAlignment(t, model, 6, rng);
      // sprinkle in gaps and ambiguity codes
      const aln = new Alignment(sim.names.map((name, i) => ({ name, seq: 'RN-Y'[i % 4] + sim.seqs[i].slice(1) })));
      near(new Likelihood(t, aln, model).logLikelihood(), bruteLikelihood(t, aln, model), 1e-9, model.name + ' n=' + n);
    }
  }
});

test('any edge can be the root, site values add up, and cached updates equal a fresh computation', () => {
  const rng = mulberry32(4);
  const t = randomTree(14, rng);
  const aln = simulateAlignment(t, RICH, 200, rng);
  const lik = new Likelihood(t, aln, RICH);
  const base = lik.logLikelihood();
  t.edges.forEach((_, e) => near(lik.logLikelihood(e), base, 1e-8));
  near(lik.siteLogLikelihoods().reduce((a, b) => a + b, 0), base, 1e-8);
  for (let k = 0; k < 60; k++) {
    lik.setLength(Math.floor(rng() * t.edges.length), rng());
    const e = Math.floor(rng() * t.edges.length);
    near(lik.logLikelihood(e), new Likelihood(t.clone(), aln, RICH).logLikelihood(), 1e-7);
  }
  lik.recomputed = 0;
  lik.logLikelihood(0);
  assert.equal(lik.recomputed, 0); // nothing is rebuilt when nothing changed
});

test('scaling survives a tree far too large for raw doubles', () => {
  const rng = mulberry32(6);
  const t = randomTree(900, rng, { height: 30 });
  const lik = new Likelihood(t, simulateAlignment(t, new Model('JC'), 5, rng), new Model('JC'));
  const x = lik.logLikelihood();
  assert.ok(Number.isFinite(x) && x / 5 < -745); // exp(-745) is where doubles hit zero
  near(lik.logLikelihood(700), x, 1e-6);
});

test('analytic branch derivatives match finite differences; Newton finds the maximum', () => {
  const rng = mulberry32(7);
  const t = randomTree(8, rng);
  const lik = new Likelihood(t, simulateAlignment(t, RICH, 300, rng), RICH);
  t.edges.forEach((_, e) => {
    const fn = lik.edgeAt(e);
    const h = 1e-5;
    const [m, c, p] = [0.2 - h, 0.2, 0.2 + h].map((x) => fn(x));
    near(c.d1, (p.f - m.f) / (2 * h), 1e-4 * (1 + Math.abs(c.d1)));
    near(c.d2, (p.d1 - m.d1) / (2 * h), 1e-4 * (1 + Math.abs(c.d2)));
    const best = maximiseLength(fn, 0.5);
    for (let x = 1e-6; x < 5; x *= 1.15) assert.ok(fn(x).f <= best.f + 1e-6);
  });
});

test('two sequence JC optimum equals the closed form distance', () => {
  const aln = new Alignment([{ name: 'x', seq: 'A'.repeat(100) }, { name: 'y', seq: 'C'.repeat(15) + 'A'.repeat(85) }]);
  const lik = new Likelihood(Tree.fromNewick('(x:0.5,y:0.5);'), aln, new Model('JC'));
  lik.optimiseEdge(0);
  near(lik.tree.edges[0].len, -0.75 * Math.log(1 - 4 * 0.15 / 3), 1e-8);
});

test('NNI evaluation predicts the likelihood of the rearranged tree', () => {
  const rng = mulberry32(12);
  const t = randomTree(9, rng);
  const lik = new Likelihood(t, simulateAlignment(t, RICH, 150, rng), RICH);
  for (const e of t.internalEdges()) {
    for (const m of evaluateNNI(lik, e).moves) {
      const u = t.clone();
      u.swapSubtrees(e, m.f, m.g);
      u.edges[e].len = m.len;
      near(new Likelihood(u, lik.aln, RICH).logLikelihood(), m.lnL, 1e-7);
    }
  }
});

test('Fitch equals Sankoff equals exhaustive labelling', () => {
  const rng = mulberry32(13);
  const cost = [[0, 2, 1, 2], [2, 0, 2, 1], [1, 2, 0, 2], [2, 1, 2, 0]];
  const unit = cost.map((r, i) => r.map((_, j) => +(i !== j)));
  for (let k = 0; k < 6; k++) {
    const t = randomTree(5, rng, { height: 1.5 });
    const aln = simulateAlignment(t, new Model('JC'), 12, rng);
    const brute = (C) => {
      let sum = 0;
      for (let p = 0; p < aln.patternCount; p++) {
        let best = Infinity;
        for (let code = 0; code < 4 ** 8; code++) {
          const s = t.names.map((_, i) => (code >> (2 * i)) & 3);
          if (t.names.some((n, i) => t.isLeaf(i) && !(aln.row(n)[p] >> s[i] & 1))) continue;
          best = Math.min(best, t.edges.reduce((x, e) => x + C[s[e.a]][s[e.b]], 0));
        }
        sum += best * aln.weights[p];
      }
      return sum;
    };
    assert.equal(fitchScore(t, aln), brute(unit));
    assert.equal(sankoffScore(t, aln), brute(unit));
    assert.equal(sankoffScore(t, aln, cost), brute(cost));
  }
});

test('NNI search from a random topology matches exhaustive search over all 105 trees', () => {
  const rng = mulberry32(21);
  const model = new Model('HKY', { freqs, kappa: 4 });
  const truth = randomTree(6, rng);
  const aln = simulateAlignment(truth, model, 400, rng);
  const all = [...allTopologies(aln.names)];
  const best = Math.max(...all.map((t) => new Likelihood(t.clone(), aln, model).optimiseBranches({ tol: 1e-6 })));
  for (const start of [0, 40, 77]) {
    near(nniSearch(new Likelihood(all[start].clone(), aln, model), { tol: 1e-5 }).lnL, best, 1e-3);
  }
});

test('Brent maximiser', () => {
  near(brentMax((x) => -((x - 1.3) ** 2), -5, 5, 1e-7).x, 1.3, 1e-5);
  near(brentMax(Math.sin, 0, 3, 1e-7).x, Math.PI / 2, 1e-5);
});

test('log likelihoods agree with IQ-TREE 3.1.4', () => {
  // Reference values from IQ-TREE (via piqtree 0.8.4) on the very alignments this simulator produces.
  const simulated = { freqs: [0.3, 0.2, 0.2, 0.3], kappa: 4, alpha: 0.5, rates: [1, 4, 0.7, 0.9, 5, 1] };
  for (const [seed, spec, want] of [[7, 'HKY+G4', -4684.4821], [5, 'K80', -5404.6867], [2, 'HKY', -5543.1748]]) {
    const rng = mulberry32(seed);
    const tree = randomTree(14, rng);
    const aln = simulateAlignment(tree, new Model(spec, simulated), 700, rng);
    near(inferML(aln, spec).lnL, want, 0.01, spec);
  }
});

test('parameters, topology and model family are recovered from long alignments', () => {
  const rng = mulberry32(30);
  const truth = randomTree(10, rng);
  const model = new Model('HKY+G4', { freqs, kappa: 5, alpha: 0.5 });
  const aln = simulateAlignment(truth, model, 6000, rng);
  const r = inferML(aln, 'HKY+G4');
  assert.equal(robinsonFoulds(r.tree, truth).distance, 0);
  near(r.model.params.kappa, 5, 0.5);
  near(r.model.params.alpha, 0.5, 0.08);
  assert.ok(r.lnL >= fitParameters(new Likelihood(truth.clone(), aln, model)) - 0.01);
  const small = simulateAlignment(truth, new Model('K80', { kappa: 5 }), 1500, rng);
  assert.equal(selectModel(small, ['JC', 'K80', 'HKY', 'K80+G4', 'HKY+G4'])[0].model, 'K80');
});

test('bootstrap weights, supports and consensus are coherent', () => {
  const rng = mulberry32(31);
  const truth = randomTree(9, rng);
  const aln = simulateAlignment(truth, new Model('JC'), 500, rng);
  assert.equal(resample(aln, rng).weights.reduce((a, b) => a + b, 0), 500);
  const trees = bootstrap(aln, { replicates: 60, rng });
  const freq = splitFrequencies(trees);
  const con = majorityConsensus(trees);
  assert.deepEqual([...con.splits().keys()].sort(), [...freq].filter(([, f]) => f > 0.5).map(([k]) => k).sort());
  const t = annotateSupport(neighbourJoining(distanceMatrix(aln)), trees);
  for (const e of t.internalEdges()) assert.ok(t.edges[e].support >= 0 && t.edges[e].support <= 100);
  const star = majorityConsensus([...allTopologies([...'ABCDE'])]); // no split has a majority
  assert.equal(star.splits().size, 0);
  assert.equal(star.edges.length, 5);
});
