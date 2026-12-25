// Time reversible nucleotide models, diagonalised once, plus discrete gamma
// and invariant site rate mixtures.

/** Cyclic Jacobi eigendecomposition of a small symmetric matrix (rows of rows). */
export function jacobiEigen(M) {
  const n = M.length;
  const A = M.map((r) => Array.from(r));
  const V = A.map((_, i) => A.map((__, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) off += A[i][j] ** 2;
    if (off < 1e-300) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (A[p][q] === 0) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const [x, y] = [A[k][p], A[k][q]];
          A[k][p] = c * x - s * y; A[k][q] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const [x, y] = [A[p][k], A[q][k]];
          A[p][k] = c * x - s * y; A[q][k] = s * x + c * y;
          const [u, v] = [V[k][p], V[k][q]];
          V[k][p] = c * u - s * v; V[k][q] = s * u + c * v;
        }
      }
    }
  }
  return { values: A.map((r, i) => r[i]), vectors: V };
}

export function logGamma(x) {
  const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - logGamma(1 - x);
  let a = 0.99999999999980993;
  for (let i = 0; i < 8; i++) a += g[i] / (x + i);
  const t = x + 6.5;
  return 0.5 * Math.log(2 * Math.PI) + (x - 0.5) * Math.log(t) - t + Math.log(a);
}

/** Regularised lower incomplete gamma P(a, x): series below a + 1, continued fraction above. */
export function gammaP(a, x) {
  if (x <= 0) return 0;
  const front = Math.exp(a * Math.log(x) - x - logGamma(a));
  if (x < a + 1) {
    let term = 1 / a;
    let sum = term;
    for (let k = 1; k < 2000 && term > sum * 1e-17; k++) { term *= x / (a + k); sum += term; }
    return front * sum;
  }
  let b = x + 1 - a;
  let c = 1e300;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 2000; i++) {
    const an = -i * (i - a);
    b += 2;
    d = 1 / (an * d + b);
    c = b + an / c;
    h *= d * c;
    if (Math.abs(d * c - 1) < 1e-16) break;
  }
  return 1 - front * h;
}

/** Yang (1994) mean of each of k equal probability slices of Gamma(alpha, alpha). */
export function discreteGamma(alpha, k) {
  const quantile = (p) => {
    let [lo, hi] = [-700, Math.log(alpha + 40 * Math.sqrt(alpha) + 100)];
    for (let i = 0; i < 200 && hi - lo > 1e-15 * Math.max(1, Math.abs(lo)); i++) {
      const mid = (lo + hi) / 2;
      if (gammaP(alpha, Math.exp(mid)) < p) lo = mid; else hi = mid;
    }
    return Math.exp((lo + hi) / 2);
  };
  const cut = [0];
  for (let i = 1; i < k; i++) cut.push(gammaP(alpha + 1, quantile(i / k)));
  cut.push(1);
  return cut.slice(1).map((c, i) => Math.max((c - cut[i]) * k, 1e-12));
}

/** Free parameters of each supported family. Rate order: AC, AG, AT, CG, CT, GT. */
export const FAMILIES = {
  JC: { free: 0, freqs: false },
  K80: { free: 1, freqs: false },
  F81: { free: 0, freqs: true },
  HKY: { free: 1, freqs: true },
  GTR: { free: 5, freqs: true },
};

export class Model {
  /**
   * @param spec family name with optional +I and +G or +G<k>, for example HKY+I+G4
   * @param params { freqs, kappa, rates, alpha, pinv }
   */
  constructor(spec = 'JC', params = {}) {
    const [family, ...mods] = spec.toUpperCase().split('+');
    if (!FAMILIES[family]) throw new Error('unknown model ' + family);
    this.family = family;
    this.gammaCats = 1;
    this.hasInvariant = false;
    for (const m of mods) {
      const g = /^G(\d*)$/.exec(m);
      if (m === 'I') this.hasInvariant = true;
      else if (g && g[1] !== '0' && g[1] !== '1') this.gammaCats = g[1] ? Number(g[1]) : 4;
      else throw new Error('unknown model modifier +' + m);
    }
    this.params = {
      kappa: 2, rates: [1, 1, 1, 1, 1, 1], alpha: 1, pinv: this.hasInvariant ? 0.1 : 0, ...params,
    };
    const f = FAMILIES[family].freqs ? this.params.freqs ?? [0.25, 0.25, 0.25, 0.25] : [0.25, 0.25, 0.25, 0.25];
    const total = f.reduce((a, b) => a + b, 0);
    this.freqs = f.map((x) => x / total);
    if (this.freqs.some((x) => !(x > 0))) throw new Error('base frequencies must be positive');
    this.#build();
  }

  get name() {
    return this.family + (this.hasInvariant ? '+I' : '') + (this.gammaCats > 1 ? '+G' + this.gammaCats : '');
  }

  /** Free substitution parameters, excluding branch lengths. */
  get parameterCount() {
    const F = FAMILIES[this.family];
    return F.free + (F.freqs ? 3 : 0) + (this.hasInvariant ? 1 : 0) + (this.gammaCats > 1 ? 1 : 0);
  }

  with(changes) { return new Model(this.name, { ...this.params, freqs: this.freqs, ...changes }); }

  #build() {
    const { kappa, rates, alpha, pinv } = this.params;
    const r = this.family === 'GTR' ? rates
      : this.family === 'K80' || this.family === 'HKY' ? [1, kappa, 1, 1, kappa, 1] : [1, 1, 1, 1, 1, 1];
    const at = [[0, 0, 1, 2], [0, 0, 3, 4], [1, 3, 0, 5], [2, 4, 5, 0]];
    const pi = this.freqs;
    const Q = pi.map((_, i) => pi.map((pj, j) => (i === j ? 0 : r[at[i][j]] * pj)));
    let mu = 0;
    for (let i = 0; i < 4; i++) {
      Q[i][i] = -(Q[i][0] + Q[i][1] + Q[i][2] + Q[i][3]);
      mu -= pi[i] * Q[i][i];
    }
    this.Q = Q.map((row) => row.map((x) => x / mu)); // one expected substitution per unit time
    // Reversibility makes diag(sqrt pi) Q diag(1/sqrt pi) symmetric, so Jacobi applies.
    const root = pi.map(Math.sqrt);
    const S = this.Q.map((row, i) => row.map((_, j) => (
      (this.Q[i][j] * root[i] / root[j] + this.Q[j][i] * root[j] / root[i]) / 2)));
    const { values, vectors } = jacobiEigen(S);
    this.lambda = values.map((v) => (Math.abs(v) < 1e-13 ? 0 : v));
    this.U = vectors.map((row, i) => row.map((x) => x / root[i]));
    this.W = vectors[0].map((_, k) => vectors.map((row, j) => row[k] * root[j]));
    const gamma = this.gammaCats > 1 ? discreteGamma(alpha, this.gammaCats) : [1];
    this.cats = gamma.map((rate) => ({
      rate: rate / (1 - pinv), weight: (1 - pinv) / gamma.length,
    }));
    if (this.hasInvariant) this.cats.push({ rate: 0, weight: pinv });
  }

  /** Transition probabilities exp(Q t) as a flat 16 entry row major array. */
  transition(t, out = new Float64Array(16)) {
    const { U, W, lambda } = this;
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += U[i][k] * Math.exp(lambda[k] * t) * W[k][j];
        out[4 * i + j] = s > 0 ? s : 0;
      }
    }
    return out;
  }
}
