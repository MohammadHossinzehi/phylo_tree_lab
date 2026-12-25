// Pairwise evolutionary distances and the clustering methods that turn them into trees.

import { Tree, nestedToTree } from './tree.js';

const PURINE = 5; // A or G
const single = (c) => c === 1 || c === 2 || c === 4 || c === 8;

/** 4x4 table of site pattern counts for two sequences, skipping ambiguous sites. */
export function countMatrix(aln, i, j) {
  const F = new Float64Array(16);
  const [x, y] = [aln.patterns[i], aln.patterns[j]];
  for (let p = 0; p < x.length; p++) {
    if (single(x[p]) && single(y[p])) F[4 * Math.log2(x[p]) + Math.log2(y[p])] += aln.weights[p];
  }
  return F;
}

/** Distances are Infinity when a pair is too diverged for the formula to apply. */
export function pairDistance(F, method = 'K80') {
  const n = F.reduce((a, b) => a + b, 0);
  if (!n) return Infinity;
  let [transitions, transversions] = [0, 0];
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      if (i === j) continue;
      if ((PURINE >> i & 1) === (PURINE >> j & 1)) transitions += F[4 * i + j];
      else transversions += F[4 * i + j];
    }
  }
  const [P, V] = [transitions / n, transversions / n];
  const ln = (x) => (x > 0 ? Math.log(x) : -Infinity);
  switch (method.toUpperCase()) {
    case 'P': return P + V;
    case 'JC': return Math.max(0, -0.75 * ln(1 - 4 * (P + V) / 3));
    case 'K80': return Math.max(0, -0.5 * ln(1 - 2 * P - V) - 0.25 * ln(1 - 2 * V));
    case 'LOGDET': {
      let margins = 0;
      for (let i = 0; i < 4; i++) {
        let [r, c] = [0, 0];
        for (let j = 0; j < 4; j++) { r += F[4 * i + j]; c += F[4 * j + i]; }
        margins += ln(r / n) + ln(c / n);
      }
      if (margins === -Infinity) return Infinity;
      return Math.max(0, -0.25 * (ln(det4(F.map((x) => x / n))) - margins / 2));
    }
    default: throw new Error('unknown distance ' + method);
  }
}

function det4(F) {
  const A = [0, 1, 2, 3].map((i) => Array.from(F.slice(4 * i, 4 * i + 4)));
  let det = 1;
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (A[p][c] === 0) return 0;
    if (p !== c) { [A[p], A[c]] = [A[c], A[p]]; det = -det; }
    det *= A[c][c];
    for (let r = c + 1; r < 4; r++) {
      const m = A[r][c] / A[c][c];
      for (let k = c; k < 4; k++) A[r][k] -= m * A[c][k];
    }
  }
  return det;
}

/** Full matrix. Saturated pairs are set to twice the largest finite distance. */
export function distanceMatrix(aln, method = 'K80') {
  const n = aln.names.length;
  const D = aln.names.map(() => new Float64Array(n));
  let [max, saturated] = [0, 0];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const d = pairDistance(countMatrix(aln, i, j), method);
      D[i][j] = D[j][i] = d;
      if (Number.isFinite(d)) max = Math.max(max, d); else saturated++;
    }
  }
  if (saturated) for (const row of D) row.forEach((d, j) => { if (!Number.isFinite(d)) row[j] = 2 * max || 1; });
  return { taxa: aln.names.slice(), D, saturated };
}

/**
 * Neighbour joining (Saitou and Nei, Studier and Keppler). With bionj = true the
 * matrix reduction weights the pair by estimated variances (Gascuel 1997).
 * Negative branch estimates are moved onto the sibling branch.
 */
export function neighbourJoining({ taxa, D: input }, { bionj = false } = {}) {
  const t = new Tree();
  let nodes = taxa.map((n) => t.addNode(n));
  let D = input.map((r) => Float64Array.from(r));
  let V = input.map((r) => Float64Array.from(r));
  if (nodes.length === 2) {
    t.addEdge(nodes[0], nodes[1], D[0][1]);
    return t;
  }
  while (nodes.length > 3) {
    const n = nodes.length;
    const R = D.map((r) => r.reduce((a, b) => a + b, 0));
    let [bi, bj, best] = [1, 0, Infinity];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < i; j++) {
        const q = (n - 2) * D[i][j] - R[i] - R[j];
        if (q < best) [bi, bj, best] = [i, j, q];
      }
    }
    const d = D[bi][bj];
    const li = d / 2 + (R[bi] - R[bj]) / (2 * (n - 2));
    const lj = d - li;
    const u = t.addNode();
    t.addEdge(u, nodes[bi], li < 0 ? 0 : lj < 0 ? d : li);
    t.addEdge(u, nodes[bj], lj < 0 ? 0 : li < 0 ? d : lj);
    let mix = 0.5;
    if (bionj && V[bi][bj] > 0) {
      let s = 0;
      for (let k = 0; k < n; k++) if (k !== bi && k !== bj) s += V[bj][k] - V[bi][k];
      mix = Math.min(1, Math.max(0, 0.5 + s / (2 * (n - 2) * V[bi][bj])));
    }
    const keep = nodes.map((_, i) => i).filter((i) => i !== bi && i !== bj);
    const reduce = (M, f) => {
      const out = keep.map((i) => Float64Array.from([...keep.map((j) => M[i][j]), f(i)]));
      out.push(Float64Array.from([...keep.map(f), 0]));
      return out;
    };
    const vij = V[bi][bj];
    const [D0, V0] = [D, V];
    D = reduce(D0, (k) => mix * (D0[bi][k] - li) + (1 - mix) * (D0[bj][k] - lj));
    V = reduce(V0, (k) => mix * V0[bi][k] + (1 - mix) * V0[bj][k] - mix * (1 - mix) * vij);
    nodes = [...keep.map((i) => nodes[i]), u];
  }
  const hub = t.addNode();
  const [[, a, b], [, , c]] = D;
  t.addEdge(hub, nodes[0], Math.max(0, (a + b - c) / 2));
  t.addEdge(hub, nodes[1], Math.max(0, (a + c - b) / 2));
  t.addEdge(hub, nodes[2], Math.max(0, (b + c - a) / 2));
  return t;
}

/** Average linkage clustering. Returns a rooted, ultrametric nested tree. */
export function upgma({ taxa, D: input }) {
  let items = taxa.map((name) => ({
    size: 1, height: 0, tree: { name, len: 0, support: null, children: [] },
  }));
  let D = input.map((r) => Array.from(r));
  while (items.length > 1) {
    let [bi, bj] = [1, 0];
    for (let i = 0; i < items.length; i++) for (let j = 0; j < i; j++) if (D[i][j] < D[bi][bj]) [bi, bj] = [i, j];
    const [x, y] = [items[bi], items[bj]];
    const height = D[bi][bj] / 2;
    x.tree.len = height - x.height;
    y.tree.len = height - y.height;
    const size = x.size + y.size;
    const keep = items.map((_, i) => i).filter((i) => i !== bi && i !== bj);
    const joined = keep.map((k) => (x.size * D[bi][k] + y.size * D[bj][k]) / size);
    D = keep.map((i, a) => [...keep.map((j) => D[i][j]), joined[a]]);
    D.push([...joined, 0]);
    items = [...keep.map((i) => items[i]), {
      size, height, tree: { name: null, len: 0, support: null, children: [x.tree, y.tree] },
    }];
  }
  return items[0].tree;
}

export const upgmaTree = (dm) => nestedToTree(upgma(dm));
