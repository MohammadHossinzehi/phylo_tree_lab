# phylo_tree_lab

Give it aligned DNA sequences and it works out the evolutionary tree that produced them. Maximum likelihood tree search, distance methods, parsimony, model selection and the bootstrap, all written from first principles in zero dependency JavaScript. It runs in Node and in the browser, and its log likelihoods agree with IQ-TREE 3.1.4.

```
$ node bin/phylo.js simulate --taxa 12 --sites 800 --model HKY+G4 --seed 7 > demo.fa
$ node bin/phylo.js ml demo.fa --bootstrap 20 --svg tree.svg
12 taxa, 800 sites, 400 patterns
HKY+G4  kappa 3.675  alpha 0.553  freqs 0.336 0.190 0.201 0.273
lnL -5545.8713  AIC 11143.74  BIC 11265.54  (0 NNI moves, 588 ms)
```

## Why it is interesting

Counting differences between sequences is not enough to find their tree. When two unrelated lineages evolve fast, they pick up the same letters by chance, and simple methods group them together. `examples/felsenstein_zone.js` reproduces this famous failure (Felsenstein 1978) on four taxa. Each cell is the percentage of 100 simulated data sets where the true tree came back:

| sites | Parsimony | UPGMA | NJ, raw distance | NJ, JC distance | ML, JC |
|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 0 | 0 | 47 | 67 |
| 300 | 0 | 0 | 0 | 58 | 81 |
| 1000 | 0 | 0 | 0 | 81 | 94 |
| 3000 | 0 | 0 | 0 | 89 | 100 |
| 10000 | 0 | 0 | 0 | 100 | 100 |

More data makes the first three methods more confident in the wrong answer. Methods that model repeated substitutions converge on the truth, and likelihood gets there with the least data.

## Quick start

Node 20 or newer. There is nothing to install.

```
git clone https://github.com/MohammadHossinzehi/phylo_tree_lab
cd phylo_tree_lab
npm test                              # 25 tests, about 10 seconds
npm run demo                          # the table above
python3 -m http.server                # then open http://localhost:8000 for the live demo
```

The command line tool reads FASTA or relaxed PHYLIP (names separated from sequences by a space):

```
node bin/phylo.js ml data.fa --model GTR+I+G4 --starts 4 --bootstrap 50
node bin/phylo.js nj data.fa --distance logdet --bootstrap 200
node bin/phylo.js select data.fa              # rank 15 models by BIC
node bin/phylo.js score data.fa tree.nwk      # likelihood and parsimony of a given tree
node bin/phylo.js compare a.nwk b.nwk         # Robinson Foulds distance
node bin/phylo.js consensus data.fa           # majority rule bootstrap consensus
```

As a library:

```js
import { parseAlignment, inferML, toSVG } from './src/index.js';

const result = inferML(parseAlignment(fastaText), 'HKY+G4');
result.lnL;                          // log likelihood
result.model.params.kappa;           // fitted transition bias
result.tree.toNewick();              // for any other tree viewer
toSVG(result.tree.midpointRoot());   // standalone figure
```

## What is inside

| File | Contents |
|---|---|
| `src/tree.js` | Unrooted trees, Newick parser and writer, splits, Robinson Foulds, NNI moves, midpoint rooting |
| `src/alignment.js` | FASTA and PHYLIP, IUPAC ambiguity codes, site pattern compression, EM base frequencies |
| `src/models.js` | JC, K80, F81, HKY and GTR with optional invariant sites and discrete gamma rates |
| `src/distance.js` | p, JC, K80 and LogDet distances, neighbour joining, BIONJ, UPGMA |
| `src/parsimony.js` | Fitch and Sankoff |
| `src/likelihood.js` | Felsenstein pruning, cached partials, underflow scaling, Newton branch optimisation |
| `src/search.js` | NNI hill climbing, parameter fitting, AIC and BIC, bootstrap, consensus trees |
| `src/simulate.js`, `src/draw.js` | Seeded trees and sequences, SVG and terminal phylograms |

## Design notes

**Two partials per edge.** Textbook pruning computes one vector per node, going up to a root. Here every edge keeps one partial for each direction, so any edge can act as the root. Changing a branch length only invalidates the partials that look through that branch, and visiting branches in depth first order keeps most of the cache warm.

**Branch lengths in the eigenbasis.** A reversible rate matrix can be symmetrised, so a small Jacobi solver is enough to diagonalise it. Projecting the two partials that face each other across an edge onto the eigenvectors turns each site likelihood into a short sum of exponentials in the branch length. The value and both derivatives are then exact and cheap, which is just what a safeguarded Newton step needs.

**Trying a rearrangement without making it.** A nearest neighbour interchange only regroups the four subtrees around an edge. Their messages are already cached, so both alternatives are scored by recombining them, with no change to the tree. A test checks that each predicted score equals a full computation on the rearranged tree.

**Underflow.** The likelihood of one site on 900 taxa is far below the smallest double. Partials are rescaled by exact powers of two, with a counter per site pattern, so scaling adds no rounding error.

## Testing

The tests lean on independent answers rather than stored output:

* Likelihood against the raw definition, a sum over every assignment of ancestral states, with gaps, ambiguity codes and GTR+I+G4.
* NNI search from several starting trees against exhaustive search over all 105 trees on six taxa.
* Fitch and Sankoff against brute force labelling of internal nodes.
* NJ and BIONJ must rebuild 40 random trees exactly from their own path lengths.
* Analytic derivatives against finite differences, and cached updates against fresh computation after 60 random edits.
* IQ-TREE 3.1.4 reference values, run through piqtree 0.8.4 on alignments from this simulator (14 taxa, 700 sites):

| Model | IQ-TREE lnL | phylo_tree_lab lnL |
|---|---:|---:|
| K80 | -5404.6867 | -5404.6867 |
| HKY | -5543.1748 | -5543.1748 |
| HKY+G4 | -4684.4821 | -4684.4807 |
| GTR+I+G4 | -5386.3480 | -5386.3477 |
| GTR+G4 | -3712.8363 | -3713.0778, or -3712.8350 with `--starts 4` |

The last row is a real local optimum: one NNI climb from the BIONJ tree stopped 0.24 log units short, and extra parsimony starting trees fixed it.

## Limits

* Nucleotides only, with no protein or codon models.
* NNI is a local search. Use `--starts` on hard data sets, and prefer IQ-TREE or RAxML for real studies with hundreds of taxa.
* GTR fits take seconds rather than milliseconds (5 to 12 seconds on the 14 taxon sets above), because rates are tuned one at a time.
* The browser demo bootstraps with fast BIONJ replicates. The `ml` command runs a full NNI search for each replicate.

## References

Felsenstein 1978 and 1981, Saitou and Nei 1987, Yang 1994, Gascuel 1997 (BIONJ), Guindon and Gascuel 2003 (PhyML).

## License

MIT
