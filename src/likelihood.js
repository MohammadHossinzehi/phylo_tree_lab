// Felsenstein pruning over directed edges, with cached partials, numerical
// scaling and exact branch derivatives in the eigenbasis of Q.

const TINY = 2 ** -200;
const HUGE = 2 ** 200;
export const MIN_LEN = 1e-8;
export const MAX_LEN = 20;

/**
 * Likelihood of an alignment on an unrooted tree.
 *
 * Every edge has two directed partials: what the data beyond one end say about
 * the state at that end. Any edge can therefore act as the root, and changing
 * one length only invalidates partials that look through it.
 */
export class Likelihood {
  constructor(tree, alignment, model) {
    this.tree = tree;
    this.aln = alignment;
    this.model = model;
    this.np = alignment.patternCount;
    this.tips = tree.names.map((n, i) => (tree.isLeaf(i) ? this.#tip(alignment.row(n)) : null));
    this.cache = new Map();
    this.recomputed = 0;
  }

  setModel(model) {
    const resize = model.cats.length !== this.model.cats.length;
    this.model = model;
    if (resize) {
      this.tips = this.tree.names.map((n, i) => (this.tree.isLeaf(i) ? this.#tip(this.aln.row(n)) : null));
    }
    this.cache.clear();
  }

  #tip(row) {
    const nc = this.model.cats.length;
    const v = new Float64Array(this.np * nc * 4);
    let o = 0;
    for (let p = 0; p < this.np; p++) {
      for (let c = 0; c < nc; c++) for (let s = 0; s < 4; s++) v[o++] = row[p] >> s & 1;
    }
    return { v, scale: new Int32Array(this.np) };
  }

  /** Partial at node built from everything except what lies across edge e. */
  partial(e, node) {
    if (this.tips[node]) return this.tips[node];
    const key = 2 * e + (this.tree.edges[e].a === node ? 0 : 1);
    let hit = this.cache.get(key);
    if (!hit) {
      const parts = this.tree.adj[node].filter((f) => f !== e).map((f) => this.across(f, node));
      hit = this.combine(parts);
      this.cache.set(key, hit);
      this.recomputed++;
    }
    return hit;
  }

  /** The far partial of edge f carried along f to node. */
  across(f, node) {
    const { v, scale } = this.partial(f, this.tree.other(f, node));
    const { cats } = this.model;
    const nc = cats.length;
    const P = cats.map((c) => this.model.transition(c.rate * this.tree.edges[f].len));
    const out = new Float64Array(v.length);
    for (let p = 0, o = 0; p < this.np; p++) {
      for (let c = 0; c < nc; c++, o += 4) {
        const M = P[c];
        const [a, b, g, t] = [v[o], v[o + 1], v[o + 2], v[o + 3]];
        out[o] = M[0] * a + M[1] * b + M[2] * g + M[3] * t;
        out[o + 1] = M[4] * a + M[5] * b + M[6] * g + M[7] * t;
        out[o + 2] = M[8] * a + M[9] * b + M[10] * g + M[11] * t;
        out[o + 3] = M[12] * a + M[13] * b + M[14] * g + M[15] * t;
      }
    }
    return { v: out, scale };
  }

  /** Product of messages meeting at a node, rescaled by powers of two before it can underflow. */
  combine(parts) {
    const v = Float64Array.from(parts[0].v);
    const scale = Int32Array.from(parts[0].scale);
    const width = this.model.cats.length * 4;
    for (let k = 1; k < parts.length; k++) {
      const { v: w, scale: s } = parts[k];
      for (let i = 0; i < v.length; i++) v[i] *= w[i];
      for (let p = 0; p < this.np; p++) {
        scale[p] += s[p];
        let max = 0;
        for (let i = p * width; i < (p + 1) * width; i++) if (v[i] > max) max = v[i];
        while (max > 0 && max < TINY) {
          for (let i = p * width; i < (p + 1) * width; i++) v[i] *= HUGE;
          max *= HUGE;
          scale[p]++;
        }
      }
    }
    return { v, scale };
  }

  /**
   * Project the two partials facing each other onto the eigenvectors of Q. Site
   * likelihood then is sum_j coef_j exp(rate_j t): cheap to evaluate, and to
   * differentiate, for any t.
   */
  edgeFunction(A, B) {
    const { U, W, lambda, freqs, cats } = this.model;
    const nj = cats.length * 4;
    const coef = new Float64Array(this.np * nj);
    const rate = new Float64Array(nj);
    cats.forEach((c, i) => lambda.forEach((l, k) => { rate[4 * i + k] = l * c.rate; }));
    for (let p = 0, o = 0; p < this.np; p++) {
      for (let c = 0; c < cats.length; c++, o += 4) {
        for (let k = 0; k < 4; k++) {
          let x = 0;
          let y = 0;
          for (let s = 0; s < 4; s++) {
            x += freqs[s] * A.v[o + s] * U[s][k];
            y += W[k][s] * B.v[o + s];
          }
          coef[o + k] = cats[c].weight * x * y;
        }
      }
    }
    let shift = 0;
    const w = this.aln.weights;
    for (let p = 0; p < this.np; p++) shift -= w[p] * (A.scale[p] + B.scale[p]) * 200 * Math.LN2;
    const E = new Float64Array(nj);
    return (t, sites = null) => {
      for (let j = 0; j < nj; j++) E[j] = Math.exp(rate[j] * t);
      let [f, d1, d2] = [shift, 0, 0];
      for (let p = 0, o = 0; p < this.np; p++) {
        let [l, g, h] = [0, 0, 0];
        for (let j = 0; j < nj; j++, o++) {
          const x = coef[o] * E[j];
          l += x; g += x * rate[j]; h += x * rate[j] * rate[j];
        }
        if (!(l > 1e-300)) l = 1e-300;
        if (sites) sites[p] = Math.log(l) - (A.scale[p] + B.scale[p]) * 200 * Math.LN2;
        f += w[p] * Math.log(l);
        d1 += w[p] * g / l;
        d2 += w[p] * (h / l - (g / l) ** 2);
      }
      return { f, d1, d2 };
    };
  }

  edgeAt(e) {
    const { a, b } = this.tree.edges[e];
    return this.edgeFunction(this.partial(e, a), this.partial(e, b));
  }

  logLikelihood(e = 0) { return this.edgeAt(e)(this.tree.edges[e].len).f; }

  /** Log likelihood of each alignment site, in original order. */
  siteLogLikelihoods() {
    const perPattern = new Float64Array(this.np);
    this.edgeAt(0)(this.tree.edges[0].len, perPattern);
    return Float64Array.from(this.aln.siteToPattern, (p) => perPattern[p]);
  }

  setLength(e, len) {
    this.tree.edges[e].len = len;
    for (const end of [this.tree.edges[e].a, this.tree.edges[e].b]) {
      for (const { node, edge } of this.tree.preorder(end, e)) {
        if (edge === e) continue;
        // The partial at the near end of edge contains e, so it is stale.
        const near = this.tree.other(edge, node);
        this.cache.delete(2 * edge + (this.tree.edges[edge].a === near ? 0 : 1));
      }
    }
  }

  optimiseEdge(e) {
    const best = maximiseLength(this.edgeAt(e), this.tree.edges[e].len);
    if (best.t !== this.tree.edges[e].len) this.setLength(e, best.t);
    return best.f;
  }

  /** Sweep all branches until a full pass gains less than tol. */
  optimiseBranches({ tol = 1e-4, maxSweeps = 50 } = {}) {
    // Depth first order keeps consecutive edges adjacent, so most partials survive.
    const order = this.tree.preorder(this.tree.leaves()[0]).slice(1).map((x) => x.edge);
    let last = this.logLikelihood();
    for (let s = 0; s < maxSweeps; s++) {
      let now = last;
      for (const e of order) now = this.optimiseEdge(e);
      if (now - last < tol) return now;
      last = now;
    }
    return last;
  }
}

/** Safeguarded Newton on the derivative; never returns a worse length than it was given. */
export function maximiseLength(fn, start) {
  let t = Math.min(Math.max(start, MIN_LEN), MAX_LEN);
  let cur = fn(t);
  let best = { t, f: cur.f };
  let [lo, hi] = [MIN_LEN, MAX_LEN];
  for (let i = 0; i < 60; i++) {
    if (cur.d1 > 0) lo = t; else hi = t;
    let next = cur.d2 < 0 ? t - cur.d1 / cur.d2 : NaN;
    if (!(next > lo && next < hi)) {
      if (t === MIN_LEN && cur.d1 <= 0) break;
      next = lo <= MIN_LEN && hi < 1e-6 ? MIN_LEN : Math.sqrt(lo * hi);
    }
    if (Math.abs(next - t) < 1e-10 + 1e-9 * t) break;
    t = next;
    cur = fn(t);
    if (cur.f > best.f) best = { t, f: cur.f };
  }
  return best;
}
