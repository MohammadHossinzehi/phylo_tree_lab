// Small parsimony: Fitch for equal costs, Sankoff for any cost matrix.

/** Minimum number of changes over all sites. Works on multifurcating trees of any shape. */
export function fitchScore(tree, aln) {
  if (tree.names.some((_, i) => tree.adj[i].length > 3)) return sankoffScore(tree, aln);
  const root = tree.leaves()[0];
  const order = tree.preorder(root);
  const sets = tree.names.map((n, i) => (tree.isLeaf(i) ? aln.row(n) : null));
  let score = 0;
  for (let i = order.length - 1; i > 0; i--) {
    const { node, edge } = order[i];
    if (sets[node]) continue;
    const [x, y] = tree.adj[node].filter((e) => e !== edge).map((e) => sets[tree.other(e, node)]);
    const out = new Uint8Array(aln.patternCount);
    for (let p = 0; p < out.length; p++) {
      out[p] = x[p] & y[p];
      if (!out[p]) { out[p] = x[p] | y[p]; score += aln.weights[p]; }
    }
    sets[node] = out;
  }
  const below = sets[order[1].node];
  sets[root].forEach((c, p) => { if (!(c & below[p])) score += aln.weights[p]; });
  return score;
}

/** Weighted parsimony; cost[i][j] is the price of i changing to j (symmetric), order ACGT. */
export function sankoffScore(tree, aln, cost = null) {
  const C = cost ?? [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 0 : 1)));
  for (let i = 0; i < 4; i++) for (let j = 0; j < i; j++) if (C[i][j] !== C[j][i]) throw new Error('cost matrix must be symmetric');
  const order = tree.preorder(tree.leaves()[0]);
  const tip = (n) => Float64Array.from({ length: aln.patternCount * 4 },
    (_, o) => (aln.row(n)[o >> 2] >> (o & 3) & 1 ? 0 : Infinity));
  const S = tree.names.map((n, i) => (tree.isLeaf(i) ? tip(n) : new Float64Array(aln.patternCount * 4)));
  for (let i = order.length - 1; i > 0; i--) {
    const { node, edge } = order[i];
    const [child, parent] = [S[node], S[tree.other(edge, node)]];
    for (let o = 0; o < child.length; o += 4) {
      for (let a = 0; a < 4; a++) {
        let best = Infinity;
        for (let b = 0; b < 4; b++) best = Math.min(best, C[a][b] + child[o + b]);
        parent[o + a] += best;
      }
    }
  }
  const root = S[order[0].node];
  let total = 0;
  for (let p = 0; p < aln.patternCount; p++) {
    total += aln.weights[p] * Math.min(root[4 * p], root[4 * p + 1], root[4 * p + 2], root[4 * p + 3]);
  }
  return total;
}
