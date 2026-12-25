#!/usr/bin/env node
import { readFileSync, writeFileSync } from 'node:fs';
import {
  parseAlignment, distanceMatrix, neighbourJoining, upgma, nestedToTree, nestedToNewick, inferML,
  selectModel, bootstrap, annotateSupport, majorityConsensus, Tree, robinsonFoulds, Likelihood, Model,
  fitParameters, fitchScore, randomTree, simulateAlignment, mulberry32, toSVG, toText,
} from '../src/index.js';

const USAGE = [
  'usage: phylo <command> [files] [options]',
  '',
  '  ml <aln>            maximum likelihood tree   --model HKY+G4 --starts 0 --bootstrap 0 --svg out.svg',
  '  nj <aln>            BIONJ tree                --distance p|jc|k80|logdet --bootstrap 0 --svg out.svg',
  '  upgma <aln>         rooted clock tree         --distance k80',
  '  select <aln>        rank substitution models by BIC',
  '  score <aln> <tree>  likelihood and parsimony of a given tree   --model HKY+G4',
  '  compare <t1> <t2>   Robinson Foulds and branch score distances',
  '  consensus <aln>     majority rule bootstrap consensus          --bootstrap 200',
  '  simulate            write a FASTA alignment   --taxa 10 --sites 1000 --model HKY --tree truth.nwk',
  '',
  'common: --seed 1',
].join('\n');

const files = [];
const opt = {};
const argv = process.argv.slice(3);
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith('--')) opt[argv[i].slice(2)] = argv[++i];
  else files.push(argv[i]);
}
const num = (k, d) => {
  const v = opt[k] === undefined ? d : Number(opt[k]);
  if (!Number.isInteger(v) || v < 0) throw new Error('--' + k + ' must be a non negative integer');
  return v;
};
const read = (i) => {
  if (!files[i]) throw new Error('missing input file\n\n' + USAGE);
  return readFileSync(files[i], 'utf8');
};

function show(tree) {
  const rooted = tree.midpointRoot();
  console.log('\n' + toText(rooted) + '\n\n' + tree.toNewick());
  if (opt.svg) writeFileSync(opt.svg, toSVG(rooted));
}

function describe(m) {
  const p = m.params;
  const parts = [];
  if (m.family === 'K80' || m.family === 'HKY') parts.push('kappa ' + p.kappa.toFixed(3));
  if (m.family === 'GTR') parts.push('AC AG AT CG CT GT ' + p.rates.map((r) => r.toFixed(3)).join(' '));
  if (m.gammaCats > 1) parts.push('alpha ' + p.alpha.toFixed(3));
  if (m.hasInvariant) parts.push('pinv ' + p.pinv.toFixed(3));
  parts.push('freqs ' + m.freqs.map((f) => f.toFixed(3)).join(' '));
  return m.name + '  ' + parts.join('  ');
}

const commands = {
  ml() {
    const aln = parseAlignment(read(0));
    const rng = mulberry32(num('seed', 1));
    const t0 = performance.now();
    const r = inferML(aln, opt.model ?? 'HKY+G4', { starts: num('starts', 0), rng });
    console.log(aln.names.length + ' taxa, ' + aln.sites + ' sites, ' + aln.patternCount + ' patterns');
    console.log(describe(r.model));
    console.log('lnL ' + r.lnL.toFixed(4) + '  AIC ' + r.aic.toFixed(2) + '  BIC ' + r.bic.toFixed(2)
      + '  (' + r.moves + ' NNI moves, ' + Math.round(performance.now() - t0) + ' ms)');
    const reps = num('bootstrap', 0);
    if (reps) annotateSupport(r.tree, bootstrap(aln, { replicates: reps, rng, method: 'ml', model: r.model }));
    show(r.tree);
  },
  nj() {
    const aln = parseAlignment(read(0));
    const dm = distanceMatrix(aln, opt.distance ?? 'k80');
    if (dm.saturated) console.error('warning: ' + dm.saturated + ' saturated pairs were capped');
    const tree = neighbourJoining(dm, { bionj: true });
    const reps = num('bootstrap', 0);
    if (reps) annotateSupport(tree, bootstrap(aln, { replicates: reps, rng: mulberry32(num('seed', 1)) }));
    show(tree);
  },
  upgma() {
    const root = upgma(distanceMatrix(parseAlignment(read(0)), opt.distance ?? 'k80'));
    console.log(toText(root) + '\n\n' + nestedToNewick(root));
    if (opt.svg) writeFileSync(opt.svg, toSVG(root));
  },
  select() {
    console.log('model        k         lnL         AIC         BIC');
    for (const r of selectModel(parseAlignment(read(0)))) {
      console.log(r.model.padEnd(9) + String(r.k).padStart(5)
        + [r.lnL, r.aic, r.bic].map((x) => x.toFixed(2).padStart(12)).join(''));
    }
  },
  score() {
    const aln = parseAlignment(read(0));
    const tree = Tree.fromNewick(read(1));
    const lik = new Likelihood(tree, aln, new Model(opt.model ?? 'HKY+G4', { freqs: aln.baseFrequencies() }));
    const lnL = fitParameters(lik);
    console.log(describe(lik.model) + '\nlnL ' + lnL.toFixed(4) + '\nparsimony ' + fitchScore(tree, aln));
    show(tree);
  },
  compare() {
    const r = robinsonFoulds(Tree.fromNewick(read(0)), Tree.fromNewick(read(1)));
    console.log('RF ' + r.distance + '  normalised ' + r.normalised.toFixed(4) + '  branch score ' + r.branchScore.toFixed(6));
  },
  consensus() {
    const trees = bootstrap(parseAlignment(read(0)), { replicates: num('bootstrap', 200), rng: mulberry32(num('seed', 1)) });
    const t = majorityConsensus(trees);
    console.log(toText(t.midpointRoot(), { width: 40 }) + '\n\n' + t.toNewick());
  },
  simulate() {
    const rng = mulberry32(num('seed', 1));
    const tree = randomTree(num('taxa', 10), rng);
    const model = new Model(opt.model ?? 'HKY', { freqs: [0.3, 0.2, 0.2, 0.3], kappa: 4, alpha: 0.5, rates: [1, 4, 0.7, 0.9, 5, 1] });
    process.stdout.write(simulateAlignment(tree, model, num('sites', 1000), rng).toFasta());
    if (opt.tree) writeFileSync(opt.tree, tree.toNewick() + '\n');
  },
};

const cmd = process.argv[2];
if (!Object.hasOwn(commands, cmd ?? '')) {
  console.log(USAGE);
  process.exitCode = cmd && cmd !== 'help' && cmd !== '--help' ? 1 : 0;
} else {
  try { commands[cmd](); } catch (err) { console.error('error: ' + err.message); process.exitCode = 1; }
}
