// Unrooted trees stored as an edge list plus adjacency, with Newick I/O,
// bipartitions, Robinson Foulds distances, NNI moves and midpoint rooting.

export class Tree {
  constructor() {
    this.names = []; // node id -> leaf name, or null for internal nodes
    this.adj = []; // node id -> incident edge ids
    this.edges = []; // edge id -> { a, b, len, support }
  }

  addNode(name = null) {
    this.names.push(name);
    this.adj.push([]);
    return this.names.length - 1;
  }

  addEdge(a, b, len = 0, support = null) {
    const id = this.edges.push({ a, b, len, support }) - 1;
    this.adj[a].push(id);
    this.adj[b].push(id);
    return id;
  }

  other(e, node) {
    const { a, b } = this.edges[e];
    return node === a ? b : a;
  }

  isLeaf(node) { return this.adj[node].length === 1; }

  leaves() { return this.names.map((_, i) => i).filter((i) => this.isLeaf(i)); }

  leafNames() { return this.leaves().map((i) => this.names[i]); }

  internalEdges() {
    return this.edges.map((_, i) => i)
      .filter((i) => !this.isLeaf(this.edges[i].a) && !this.isLeaf(this.edges[i].b));
  }

  totalLength() { return this.edges.reduce((s, e) => s + e.len, 0); }

  clone() {
    const t = new Tree();
    t.names = this.names.slice();
    t.adj = this.adj.map((x) => x.slice());
    t.edges = this.edges.map((e) => ({ ...e }));
    return t;
  }

  /** Exchange the subtree behind edge f (at one end of e) with the one behind g (at the other end). */
  swapSubtrees(e, f, g) {
    const { a, b } = this.edges[e];
    if (!this.adj[a].includes(f) || !this.adj[b].includes(g) || f === e || g === e) {
      throw new Error('swapSubtrees: f and g must hang off opposite ends of e');
    }
    this.#reattach(f, a, b);
    this.#reattach(g, b, a);
  }

  #reattach(edge, from, to) {
    const E = this.edges[edge];
    if (E.a === from) E.a = to; else E.b = to;
    this.adj[from].splice(this.adj[from].indexOf(edge), 1);
    this.adj[to].push(edge);
  }

  /** Visit nodes away from start; returns [{ node, edge }] in preorder. */
  preorder(start, blocked = -1) {
    const out = [];
    const stack = [{ node: start, edge: blocked }];
    while (stack.length) {
      const it = stack.pop();
      out.push(it);
      for (const e of this.adj[it.node]) {
        if (e !== it.edge) stack.push({ node: this.other(e, it.node), edge: e });
      }
    }
    return out;
  }

  /**
   * Map from canonical split key to edge id. A split is a BigInt mask over the
   * sorted taxon list, complemented if needed so the first taxon is never in it.
   */
  splits({ trivial = false } = {}) {
    const taxa = this.leafNames().sort();
    const index = new Map(taxa.map((n, i) => [n, i]));
    const full = (1n << BigInt(taxa.length)) - 1n;
    const root = this.leaves().find((l) => this.names[l] === taxa[0]);
    const order = this.preorder(root);
    const mask = new Array(this.names.length).fill(0n);
    const out = new Map();
    for (let i = order.length - 1; i > 0; i--) {
      const { node, edge } = order[i];
      if (this.isLeaf(node)) mask[node] = 1n << BigInt(index.get(this.names[node]));
      mask[this.other(edge, node)] |= mask[node];
      const m = mask[node];
      const isTrivial = (m & (m - 1n)) === 0n || (full ^ m) === 1n;
      if (trivial || !isTrivial) out.set(m, edge);
    }
    return out;
  }

  /** Leaf to leaf path lengths, ordered by sorted taxon name. */
  patristic() {
    const taxa = this.leafNames().sort();
    const pos = new Map(taxa.map((n, i) => [n, i]));
    const D = taxa.map(() => new Float64Array(taxa.length));
    for (const l of this.leaves()) {
      const dist = new Float64Array(this.names.length);
      for (const { node, edge } of this.preorder(l)) {
        if (edge >= 0) dist[node] = dist[this.other(edge, node)] + this.edges[edge].len;
        if (this.isLeaf(node)) D[pos.get(this.names[l])][pos.get(this.names[node])] = dist[node];
      }
    }
    return { taxa, D };
  }

  /** Nested { name, len, support, children } view hanging from a node or from a point on an edge. */
  rootedAt({ node = null, edge = null, fraction = 0.5 }) {
    const build = (n, via, len) => ({
      name: this.isLeaf(n) ? this.names[n] : null,
      len,
      support: via === null || this.isLeaf(n) ? null : this.edges[via].support,
      children: this.isLeaf(n) && via !== null ? [] : this.adj[n]
        .filter((e) => e !== via)
        .map((e) => build(this.other(e, n), e, this.edges[e].len)),
    });
    if (edge === null) return build(node, null, 0);
    const { a, b, len } = this.edges[edge];
    return {
      name: null, len: 0, support: null,
      children: [build(a, edge, len * fraction), build(b, edge, len * (1 - fraction))],
    };
  }

  /** Root halfway along the longest leaf to leaf path. */
  midpointRoot() {
    const far = (from) => {
      const dist = new Float64Array(this.names.length);
      const via = new Int32Array(this.names.length).fill(-1);
      let best = from;
      for (const { node, edge } of this.preorder(from)) {
        if (edge < 0) continue;
        via[node] = edge;
        dist[node] = dist[this.other(edge, node)] + this.edges[edge].len;
        if (this.isLeaf(node) && (best === from || dist[node] > dist[best])) best = node;
      }
      return { best, dist, via };
    };
    const start = far(this.leaves()[0]).best;
    const { best, dist, via } = far(start);
    const half = dist[best] / 2;
    let n = best;
    while (dist[this.other(via[n], n)] > half) n = this.other(via[n], n);
    const E = this.edges[via[n]];
    const fromN = E.len > 0 ? (dist[n] - half) / E.len : 0.5;
    return this.rootedAt({ edge: via[n], fraction: E.a === n ? fromN : 1 - fromN });
  }

  toNewick({ digits = 6, supports = true } = {}) {
    const inner = this.names.findIndex((_, i) => !this.isLeaf(i));
    const root = inner >= 0 ? this.rootedAt({ node: inner }) : this.rootedAt({ edge: 0 });
    return nestedToNewick(root, { digits, supports });
  }

  static fromNewick(text) { return nestedToTree(parseNewick(text)); }
}

const quoteName = (s) => (/^[^\s()[\]{}/\\,;:='"]+$/.test(s) && !s.includes('_') ? s
  : /^[\w.|-]+$/.test(s) ? s : "'" + s.replace(/'/g, "''") + "'");

export function nestedToNewick(root, { digits = 6, supports = true } = {}) {
  const go = (n, top) => {
    let s = n.children.length ? '(' + n.children.map((c) => go(c, false)).join(',') + ')' : quoteName(n.name);
    if (n.children.length && supports && n.support !== null) s += String(+n.support.toFixed(4));
    return top ? s : s + ':' + String(+n.len.toFixed(digits));
  };
  return go(root, true) + ';';
}

/** Newick parser with quoted labels, nested [comments] and numeric support labels. */
export function parseNewick(text) {
  let i = 0;
  const fail = (msg) => { throw new SyntaxError('Newick: ' + msg + ' at offset ' + i); };
  const skip = () => {
    for (;;) {
      while (i < text.length && /\s/.test(text[i])) i++;
      if (text[i] !== '[') return;
      let depth = 0;
      do {
        if (i >= text.length) fail('unterminated comment');
        if (text[i] === '[') depth++;
        if (text[i] === ']') depth--;
        i++;
      } while (depth);
    }
  };
  const label = () => {
    skip();
    if (text[i] === "'") {
      let s = '';
      for (i++; ; i++) {
        if (i >= text.length) fail('unterminated quoted label');
        if (text[i] !== "'") s += text[i];
        else if (text[i + 1] === "'") { s += "'"; i++; } else break;
      }
      i++;
      return s;
    }
    const start = i;
    while (i < text.length && !/[\s()[\],;:]/.test(text[i])) i++;
    return text.slice(start, i);
  };
  const node = () => {
    skip();
    const n = { name: null, len: 0, support: null, children: [] };
    if (text[i] === '(') {
      do { i++; n.children.push(node()); skip(); } while (text[i] === ',');
      if (text[i] !== ')') fail("expected ',' or ')'");
      i++;
      const l = label();
      if (l !== '' && Number.isFinite(Number(l))) n.support = Number(l);
    } else {
      n.name = label();
      if (!n.name) fail('expected a leaf name');
    }
    skip();
    if (text[i] === ':') {
      i++;
      const raw = label();
      n.len = Number(raw);
      if (raw === '' || !Number.isFinite(n.len)) fail('bad branch length');
    }
    skip();
    return n;
  };
  const root = node();
  if (text[i] !== ';') fail("expected ';'");
  i++;
  skip();
  if (i < text.length) fail('unexpected text after the tree');
  return root;
}

/** Convert a nested tree to an unrooted one, dissolving nodes with a single child or a two way root. */
export function nestedToTree(root) {
  const t = new Tree();
  const seen = new Set();
  const place = (n, parent, len, support) => {
    if (n.children.length === 1) {
      place(n.children[0], parent, len + n.children[0].len, support ?? n.children[0].support);
      return;
    }
    if (!n.children.length) {
      if (seen.has(n.name)) throw new Error('duplicate taxon ' + n.name);
      seen.add(n.name);
    }
    const id = t.addNode(n.children.length ? null : n.name);
    t.addEdge(parent, id, len, n.children.length ? support : null);
    for (const c of n.children) place(c, id, c.len, c.support);
  };
  let r = root;
  while (r.children.length === 1) r = r.children[0];
  if (r.children.length < 2) throw new Error('a tree needs at least two leaves');
  if (r.children.length === 2) {
    const [x, y] = r.children;
    const len = x.len + y.len;
    const support = x.support ?? y.support;
    // Hang the other child from whichever side can act as the starting node.
    let [p, q] = x.children.length ? [x, y] : [y, x];
    while (p.children.length === 1) p = p.children[0];
    if (!p.children.length) seen.add(p.name);
    const id = t.addNode(p.children.length ? null : p.name);
    for (const c of p.children) place(c, id, c.len, c.support);
    place(q, id, len, support);
  } else {
    const id = t.addNode(null);
    for (const c of r.children) place(c, id, c.len, c.support);
  }
  return t;
}

/** Symmetric difference of internal splits, plus the normalised value and branch score. */
export function robinsonFoulds(t1, t2) {
  if (t1.leafNames().sort().join('\0') !== t2.leafNames().sort().join('\0')) {
    throw new Error('trees must share the same taxa');
  }
  const [s1, s2] = [t1.splits(), t2.splits()];
  let shared = 0;
  for (const k of s1.keys()) if (s2.has(k)) shared++;
  const distance = s1.size + s2.size - 2 * shared;
  const [f1, f2] = [t1.splits({ trivial: true }), t2.splits({ trivial: true })];
  let score = 0;
  for (const k of new Set([...f1.keys(), ...f2.keys()])) {
    const x = f1.has(k) ? t1.edges[f1.get(k)].len : 0;
    const y = f2.has(k) ? t2.edges[f2.get(k)].len : 0;
    score += (x - y) ** 2;
  }
  const max = s1.size + s2.size;
  return { distance, normalised: max ? distance / max : 0, branchScore: Math.sqrt(score) };
}

/** Every unrooted binary topology on the given names: (2n - 5)!! trees. Oracle use only. */
export function* allTopologies(names, len = 0.1) {
  if (names.length < 3) throw new Error('need at least three taxa');
  const base = new Tree();
  const hub = base.addNode();
  for (const n of names.slice(0, 3)) base.addEdge(hub, base.addNode(n), len);
  function* grow(t, k) {
    if (k === names.length) { yield t; return; }
    for (let e = 0; e < t.edges.length; e++) yield* grow(insertLeaf(t, e, names[k], len), k + 1);
  }
  yield* grow(base, 3);
}

/** Copy of t with a new leaf grafted onto the middle of edge e. */
export function insertLeaf(t, e, name, len = 0.1) {
  const u = t.clone();
  const E = u.edges[e];
  const mid = u.addNode();
  const far = E.b;
  const half = E.len / 2;
  E.b = mid;
  E.len = half;
  u.adj[far].splice(u.adj[far].indexOf(e), 1);
  u.adj[mid].push(e);
  u.addEdge(mid, far, half, E.support);
  u.addEdge(mid, u.addNode(name), len);
  return u;
}
