// Seeded random trees and sequence evolution along them.

import { Alignment } from './alignment.js';
import { nestedToTree } from './tree.js';

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Pure birth tree with n tips; each branch then gets its own rate so the clock does not hold. */
export function randomTree(n, rng, { height = 0.4, clock = false } = {}) {
  let live = Array.from({ length: n }, (_, i) => ({
    name: 'T' + String(i + 1).padStart(2, '0'), len: 0, support: null, children: [],
  }));
  let depth = 0;
  while (live.length > 1) {
    const wait = -Math.log(1 - rng()) / live.length;
    depth += wait;
    for (const x of live) x.len += wait;
    const pick = () => live.splice(Math.floor(rng() * live.length), 1)[0];
    const children = [pick(), pick()];
    live.push({ name: null, len: 0, support: null, children });
  }
  const scale = (x) => {
    x.len *= height / depth * (clock ? 1 : Math.exp(1.2 * (rng() - 0.5)));
    x.children.forEach(scale);
  };
  scale(live[0]);
  return nestedToTree(live[0]);
}

const draw = (weights, rng) => {
  let u = rng() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < weights.length - 1; i++) { u -= weights[i]; if (u < 0) return i; }
  return weights.length - 1;
};

/** Evolve an alignment along the tree: root states from pi, then exp(Q r t) on every edge. */
export function simulateAlignment(tree, model, sites, rng) {
  const order = tree.preorder(tree.leaves()[0]);
  const cat = Array.from({ length: sites }, () => draw(model.cats.map((c) => c.weight), rng));
  const state = tree.names.map(() => new Uint8Array(sites));
  for (const { node, edge } of order) {
    if (edge < 0) {
      for (let s = 0; s < sites; s++) state[node][s] = draw(model.freqs, rng);
      continue;
    }
    const from = state[tree.other(edge, node)];
    const P = model.cats.map((c) => {
      const flat = model.transition(c.rate * tree.edges[edge].len);
      return [0, 1, 2, 3].map((i) => Array.from(flat.slice(4 * i, 4 * i + 4)));
    });
    for (let s = 0; s < sites; s++) state[node][s] = draw(P[cat[s]][from[s]], rng);
  }
  return new Alignment(tree.leaves()
    .map((l) => ({ name: tree.names[l], seq: Array.from(state[l], (x) => 'ACGT'[x]).join('') }))
    .sort((x, y) => (x.name < y.name ? -1 : 1)));
}
