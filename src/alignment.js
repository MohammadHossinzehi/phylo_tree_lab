// Alignment parsing (FASTA, relaxed PHYLIP) and compression into weighted site patterns.

/** Bit masks over A=1, C=2, G=4, T=8. Gaps and N carry no information. */
const IUPAC = {
  A: 1, C: 2, G: 4, T: 8, U: 8, R: 5, Y: 10, S: 6, W: 9, K: 12, M: 3,
  B: 14, D: 13, H: 11, V: 7, N: 15, X: 15, '-': 15, '?': 15,
};

export function parseAlignment(text) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error('empty alignment');
  return trimmed[0] === '>' ? parseFasta(trimmed) : parsePhylip(trimmed);
}

export function parseFasta(text) {
  const records = [];
  for (const line of text.split(/\r?\n/)) {
    if (line[0] === '>') records.push({ name: line.slice(1).trim().split(/\s+/)[0], seq: '' });
    else if (line.trim()) {
      if (!records.length) throw new Error('FASTA: sequence before the first header');
      records.at(-1).seq += line.replace(/\s+/g, '');
    }
  }
  return new Alignment(records);
}

/** Sequential or interleaved PHYLIP with whitespace separated names. */
export function parsePhylip(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  const [n, m] = lines[0].trim().split(/\s+/).map(Number);
  if (!Number.isInteger(n) || !Number.isInteger(m)) throw new Error('PHYLIP: bad header');
  const records = [];
  let row = 1;
  for (; records.length < n; row++) {
    if (row >= lines.length) throw new Error('PHYLIP: expected ' + n + ' sequences');
    const [name, ...rest] = lines[row].trim().split(/\s+/);
    records.push({ name, seq: rest.join('') });
  }
  for (let k = 0; row < lines.length; row++, k++) records[k % n].seq += lines[row].replace(/\s+/g, '');
  const bad = records.find((r) => r.seq.length !== m);
  if (bad) throw new Error('PHYLIP: ' + bad.name + ' has ' + bad.seq.length + ' sites, header says ' + m);
  return new Alignment(records);
}

export class Alignment {
  constructor(records) {
    if (records.length < 2) throw new Error('need at least two sequences');
    this.names = records.map((r) => r.name);
    this.seqs = records.map((r) => r.seq.toUpperCase());
    this.sites = this.seqs[0].length;
    if (new Set(this.names).size !== this.names.length) throw new Error('duplicate sequence names');
    if (!this.sites) throw new Error('sequences are empty');
    const codes = this.seqs.map((s, i) => {
      if (s.length !== this.sites) throw new Error(this.names[i] + ' has a different length');
      return Uint8Array.from(s, (ch, j) => {
        const c = IUPAC[ch];
        if (!c) throw new Error('unknown character ' + ch + ' in ' + this.names[i] + ' at site ' + (j + 1));
        return c;
      });
    });
    // Identical columns have identical likelihoods, so each is computed once and weighted.
    const seen = new Map();
    this.siteToPattern = new Uint32Array(this.sites);
    const firstSite = [];
    for (let j = 0; j < this.sites; j++) {
      const key = codes.map((c) => c[j].toString(16)).join('');
      if (!seen.has(key)) { seen.set(key, firstSite.length); firstSite.push(j); }
      this.siteToPattern[j] = seen.get(key);
    }
    this.patterns = codes.map((c) => Uint8Array.from(firstSite, (j) => c[j]));
    this.weights = new Float64Array(firstSite.length);
    for (const p of this.siteToPattern) this.weights[p]++;
  }

  get patternCount() { return this.weights.length; }

  row(name) {
    const i = this.names.indexOf(name);
    if (i < 0) throw new Error('no sequence for taxon ' + name);
    return this.patterns[i];
  }

  /** Same patterns, new weights: how bootstrap replicates avoid rebuilding anything. */
  reweighted(weights) {
    const copy = Object.create(Alignment.prototype);
    return Object.assign(copy, this, { weights });
  }

  /** Empirical base frequencies, sharing ambiguous characters out by EM. */
  baseFrequencies() {
    let f = [0.25, 0.25, 0.25, 0.25];
    for (let round = 0; round < 50; round++) {
      const count = [0, 0, 0, 0];
      for (const row of this.patterns) {
        for (let p = 0; p < row.length; p++) {
          if (row[p] === 15) continue;
          let z = 0;
          for (let s = 0; s < 4; s++) if (row[p] >> s & 1) z += f[s];
          for (let s = 0; s < 4; s++) if (row[p] >> s & 1) count[s] += this.weights[p] * f[s] / z;
        }
      }
      // A tiny pseudo count keeps every frequency positive so Q stays reversible.
      const total = count.reduce((a, b) => a + b, 0) + 4e-3;
      f = count.map((c) => (c + 1e-3) / total);
    }
    return f;
  }

  toFasta() { return this.names.map((n, i) => '>' + n + '\n' + this.seqs[i] + '\n').join(''); }
}
