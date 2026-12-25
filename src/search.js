// Maximum likelihood tree search by nearest neighbour interchange, joint model
// fitting, information criteria and the nonparametric bootstrap.

import { Likelihood, maximiseLength, MIN_LEN } from './likelihood.js';
import { Model } from './models.js';
import { distanceMatrix, neighbourJoining } from './distance.js';
import { Tree, insertLeaf } from './tree.js';
import { fitchScore } from './parsimony.js';

/** Brent's method for a one dimensional maximum on [lo, hi]. */
export function brentMax(f, lo, hi, tol = 1e-4) {
  const g = (3 - Math.sqrt(5)) / 2;
  let [a, b] = [lo, hi];
  let x = a + g * (b - a);
  let [w, v] = [x, x];
  let fx = f(x);
  let [fw, fv, d, e] = [fx, fx, 0, 0];
  for (let i = 0; i < 100; i++) {
    const m = (a + b) / 2;
    if (Math.abs(x - m) <= 2 * tol - (b - a) / 2) break;
    let golden = true;
    if (Math.abs(e) > tol) {
      let r = (x - w) * (fv - fx);
      let q = (x - v) * (fw - fx);
      let p = (x - v) * q - (x - w) * r;
      q = 2 * (q - r);
      if (q > 0) p = -p; else q = -q;
      r = e;
      e = d;
      if (Math.abs(p) < Math.abs(q * r / 2) && p > q * (a - x) && p < q * (b - x)) {
        d = p / q;
        golden = false;
      }
    }
    if (golden) { e = x < m ? b - x : a - x; d = g * e; }
    const u = x + (Math.abs(d) >= tol ? d : Math.sign(d) * tol);
    const fu = f(u);
    if (fu >= fx) {
      if (u < x) b = x; else a = x;
      [v, fv, w, fw, x, fx] = [w, fw, x, fx, u, fu];
    } else {
      if (u < x) a = u; else b = u;
      if (fu >= fw || w === x) [v, fv, w, fw] = [w, fw, u, fu];
      else if (fu >= fv || v === x || v === w) [v, fv] = [u, fu];
    }
  }
  return { x, f: fx };
}

/** Alternate branch sweeps with one dimensional searches over each free model parameter. */
export function fitParameters(lik, { tol = 1e-3, maxRounds = 30 } = {}) {
  const tune = (make, lo, hi) => {
    const before = lik.model;
    const base = lik.logLikelihood();
    const { x, f } = brentMax((u) => { lik.setModel(make(u)); return lik.logLikelihood(); }, lo, hi);
    lik.setModel(f > base ? make(x) : before);
    return Math.max(f, base);
  };
  let last = lik.optimiseBranches({ tol });
  for (let round = 0; round < maxRounds; round++) {
    const m = () => lik.model;
    if (m().family === 'K80' || m().family === 'HKY') {
      tune((u) => m().with({ kappa: Math.exp(u) }), Math.log(0.05), Math.log(200));
    }
    if (m().family === 'GTR') {
      for (let k = 0; k < 5; k++) { // GT stays at 1 as the reference rate
        tune((u) => m().with({ rates: m().params.rates.map((r, i) => (i === k ? Math.exp(u) : r)) }),
          Math.log(1e-3), Math.log(1e3));
      }
    }
    if (m().gammaCats > 1) tune((u) => m().with({ alpha: Math.exp(u) }), Math.log(0.02), Math.log(100));
    if (m().hasInvariant) tune((u) => m().with({ pinv: u }), 1e-6, 0.99);
    const now = lik.optimiseBranches({ tol });
    if (now - last < tol) return now;
    last = now;
  }
  return last;
}

/**
 * Score both rearrangements around internal edge e without touching the tree.
 * The four surrounding messages already hold everything needed; only the central
 * branch is optimised.
 */
export function evaluateNNI(lik, e) {
  const { tree } = lik;
  const { a, b, len } = tree.edges[e];
  const [f1, f2] = tree.adj[a].filter((x) => x !== e);
  const [g1, g2] = tree.adj[b].filter((x) => x !== e);
  const [F1, F2, G1, G2] = [[f1, a], [f2, a], [g1, b], [g2, b]].map(([x, n]) => lik.across(x, n));
  const score = (A, B) => maximiseLength(lik.edgeFunction(lik.combine(A), lik.combine(B)), len);
  return {
    current: score([F1, F2], [G1, G2]),
    moves: [
      { f: f1, g: g1, ...renamed(score([G1, F2], [F1, G2])) },
      { f: f1, g: g2, ...renamed(score([G2, F2], [G1, F1])) },
    ],
  };
}
const renamed = ({ t, f }) => ({ len: t, lnL: f });

/** Hill climb over NNI moves, taking each improvement as soon as it is found. */
export function nniSearch(lik, { tol = 1e-3, maxPasses = 100, onStep = null } = {}) {
  const { tree } = lik;
  let best = lik.optimiseBranches({ tol: 0.01 });
  let accepted = 0;
  for (let pass = 0; pass < maxPasses; pass++) {
    let improved = false;
    for (const e of tree.internalEdges()) {
      const { current, moves } = evaluateNNI(lik, e);
      const move = moves[0].lnL > moves[1].lnL ? moves[0] : moves[1];
      if (move.lnL <= current.f + tol) continue;
      const { a, b } = tree.edges[e];
      tree.swapSubtrees(e, move.f, move.g);
      tree.edges[e].len = move.len;
      lik.cache.clear();
      for (const x of new Set([...tree.adj[a], ...tree.adj[b]])) best = lik.optimiseEdge(x);
      accepted++;
      improved = true;
      if (onStep) onStep({ accepted, lnL: best });
    }
    best = lik.optimiseBranches({ tol: improved ? 0.01 : tol });
    if (!improved) break;
  }
  return { lnL: best, accepted };
}

/** Randomised stepwise addition under parsimony: a diverse source of starting trees. */
export function stepwiseParsimony(aln, rng) {
  const names = aln.names.slice();
  for (let i = names.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [names[i], names[j]] = [names[j], names[i]];
  }
  let t = new Tree();
  const hub = t.addNode();
  for (const n of names.slice(0, 3)) t.addEdge(hub, t.addNode(n), 0.1);
  for (const n of names.slice(3)) {
    let best = null;
    for (let e = 0; e < t.edges.length; e++) {
      const u = insertLeaf(t, e, n);
      const s = fitchScore(u, aln);
      if (!best || s < best.s) best = { s, u };
    }
    t = best.u;
  }
  for (const E of t.edges) E.len = 0.1;
  return t;
}

/**
 * Full maximum likelihood inference: BIONJ start plus optional parsimony starts,
 * alternating topology search with model fitting until neither helps.
 */
export function inferML(aln, spec = 'HKY+G4', { starts = 0, rng = Math.random, onStep = null } = {}) {
  if (aln.names.length < 3) throw new Error('maximum likelihood search needs at least three taxa');
  const model = new Model(spec, { freqs: aln.baseFrequencies() });
  const trees = [neighbourJoining(distanceMatrix(aln, 'JC'), { bionj: true })];
  for (let i = 0; i < starts; i++) trees.push(stepwiseParsimony(aln, rng));
  let best = null;
  for (const tree of trees) {
    for (const E of tree.edges) E.len = Math.max(E.len, 1e-4);
    const lik = new Likelihood(tree, aln, best ? best.model : model);
    let lnL = fitParameters(lik, { tol: 0.1 });
    let moves = 0;
    for (;;) {
      const r = nniSearch(lik, { onStep });
      moves += r.accepted;
      const now = fitParameters(lik);
      const stop = r.accepted === 0 && now - lnL < 1e-2;
      lnL = now;
      if (stop) break;
    }
    if (!best || lnL > best.lnL) best = { tree, model: lik.model, lnL, moves };
  }
  return { ...best, ...criteria(best.lnL, best.model, aln) };
}

export function criteria(lnL, model, aln) {
  const k = 2 * aln.names.length - 3 + model.parameterCount;
  const n = aln.sites;
  return {
    k,
    aic: 2 * k - 2 * lnL,
    aicc: n - k - 1 > 0 ? 2 * k - 2 * lnL + 2 * k * (k + 1) / (n - k - 1) : Infinity,
    bic: k * Math.log(n) - 2 * lnL,
  };
}

/** Fit every candidate on one fixed BIONJ topology and rank by BIC. */
export function selectModel(aln, specs = ['JC', 'K80', 'F81', 'HKY', 'GTR'].flatMap((m) => [m, m + '+I', m + '+G4'])) {
  const base = neighbourJoining(distanceMatrix(aln, 'JC'), { bionj: true });
  for (const E of base.edges) E.len = Math.max(E.len, 1e-4);
  const freqs = aln.baseFrequencies();
  return specs.map((spec) => {
    const lik = new Likelihood(base.clone(), aln, new Model(spec, { freqs }));
    const lnL = fitParameters(lik, { tol: 0.01 });
    return { model: lik.model.name, lnL, params: lik.model.params, ...criteria(lnL, lik.model, aln) };
  }).sort((x, y) => x.bic - y.bic);
}

/** Resample sites with replacement, expressed as new pattern weights. */
export function resample(aln, rng) {
  const w = new Float64Array(aln.patternCount);
  for (let i = 0; i < aln.sites; i++) w[aln.siteToPattern[Math.floor(rng() * aln.sites)]]++;
  return aln.reweighted(w);
}

/** Bootstrap with either fast BIONJ replicates or full NNI searches under a fixed model. */
export function bootstrap(aln, { replicates = 100, rng = Math.random, method = 'nj', model = null, onStep = null } = {}) {
  const trees = [];
  for (let r = 0; r < replicates; r++) {
    const sample = resample(aln, rng);
    const tree = neighbourJoining(distanceMatrix(sample, 'K80'), { bionj: true });
    if (method === 'ml') {
      for (const E of tree.edges) E.len = Math.max(E.len, MIN_LEN);
      nniSearch(new Likelihood(tree, sample, model ?? new Model('JC')), { tol: 0.01 });
    }
    trees.push(tree);
    if (onStep) onStep(r + 1, replicates);
  }
  return trees;
}

export function splitFrequencies(trees) {
  const count = new Map();
  for (const t of trees) for (const k of t.splits().keys()) count.set(k, (count.get(k) ?? 0) + 1);
  for (const [k, c] of count) count.set(k, c / trees.length);
  return count;
}

/** Write bootstrap percentages onto the internal edges of a tree. */
export function annotateSupport(tree, trees) {
  const freq = splitFrequencies(trees);
  for (const [k, e] of tree.splits()) tree.edges[e].support = 100 * (freq.get(k) ?? 0);
  return tree;
}

/** Majority rule consensus. Splits above one half are always mutually compatible. */
export function majorityConsensus(trees, threshold = 0.5) {
  if (threshold < 0.5) throw new Error('threshold must be at least 0.5');
  const taxa = trees[0].leafNames().sort();
  const kept = [...splitFrequencies(trees)].filter(([, f]) => f > threshold);
  const size = (m) => { let c = 0; for (; m; m &= m - 1n) c++; return c; };
  kept.sort((x, y) => size(y[0]) - size(x[0])); // big clusters first, so parents exist before children
  const t = new Tree();
  const placed = [{ mask: (1n << BigInt(taxa.length)) - 1n, node: t.addNode() }];
  const host = (m) => placed.findLast((c) => (c.mask & m) === m).node;
  for (const [mask, f] of kept) {
    const parent = host(mask);
    const node = t.addNode();
    t.addEdge(parent, node, 1, 100 * f);
    placed.push({ mask, node });
  }
  taxa.forEach((n, i) => t.addEdge(host(1n << BigInt(i)), t.addNode(n), 1));
  return t;
}
