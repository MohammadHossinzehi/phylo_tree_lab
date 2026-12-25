// Long branch attraction (Felsenstein 1978). The true tree is ((A,B),(C,D)), but A and C
// evolve fast. Parsimony converges on the wrong tree as data grow; likelihood on the right one.

import {
  Tree, Model, Likelihood, allTopologies, simulateAlignment, mulberry32, fitchScore, robinsonFoulds,
  upgmaTree, neighbourJoining, distanceMatrix,
} from '../src/index.js';

const reps = Number(process.argv[2] ?? 100);
const truth = Tree.fromNewick('((A:0.9,B:0.06):0.06,(C:0.9,D:0.06):0.0);');
const jc = new Model('JC');
const candidates = [...allTopologies(['A', 'B', 'C', 'D'])];
const pick = (score) => candidates.reduce((best, t) => {
  const s = score(t);
  return !best || s > best.s ? { s, t } : best;
}, null).t;

const methods = {
  Parsimony: (aln) => pick((t) => -fitchScore(t, aln)),
  UPGMA: (aln) => upgmaTree(distanceMatrix(aln, 'JC')),
  'NJ, p': (aln) => neighbourJoining(distanceMatrix(aln, 'P')),
  'NJ, JC': (aln) => neighbourJoining(distanceMatrix(aln, 'JC')),
  'ML, JC': (aln) => pick((t) => new Likelihood(t.clone(), aln, jc).optimiseBranches()),
};

console.log('percent of ' + reps + ' data sets where the true tree is recovered\n');
console.log('sites'.padEnd(8) + Object.keys(methods).map((m) => m.padStart(11)).join(''));
for (const sites of [100, 300, 1000, 3000, 10000]) {
  const rng = mulberry32(sites);
  const hits = Object.keys(methods).map(() => 0);
  for (let r = 0; r < reps; r++) {
    const aln = simulateAlignment(truth, jc, sites, rng);
    Object.values(methods).forEach((f, i) => { if (robinsonFoulds(truth, f(aln)).distance === 0) hits[i]++; });
  }
  console.log(String(sites).padEnd(8) + hits.map((h) => String(Math.round(100 * h / reps)).padStart(11)).join(''));
}
