# Protocol v0.1 · Learning from a handful of encounters

[Back to the demonstration](../README.md)

This experiment measures how the choice of training examples affects classification under a fixed label vocabulary. **Support** means the labeled examples used to fit a classifier. **Queries** are the held-out examples used to score it. The synthetic exercise tests the machinery needed for a future study of frozen image embeddings. It cannot measure visual representation quality, unseen-species learning, detection recall or field accuracy.

## The fixture

The [generator](../src/data.mjs) builds a fixed 12-dimensional vector for each observation. Paired classes share a feature. A source-specific offset and a different shift for each class make some local queries resemble a neighboring class. Views of an encounter share a perturbed center. Queries within each survey also share an offset.

| Partition | Groups | Rows | Distribution |
| --- | ---: | ---: | --- |
| External support | 60 | 96 | Ten groups each for A–F |
| Local support | 10 | 20 | Three groups each for A and B, two each for C and D |
| Local queries | 5 | 45 | A–F have 15, 9, 7, 5, 6 and 3 queries respectively |

One row has six fields. `id` is unique, `label` is a class, `group` names an encounter or query survey, `source` is external or local, `split` is support or query, and `vector` is a finite nonzero numeric array of consistent length. The input validator runs before selection. It rejects any group crossing sources or splits, including groups that would never be drawn. It cannot detect two identifiers that refer to the same physical encounter. That task belongs upstream.

## Selection and pairing

1. Use the support vocabulary throughout. Each class needs at least five distinct external groups. Query-only classes are an error. Support-only classes can compete and have no recall denominator.
2. For each draw, label and source, order the groups by a seeded SHA-256 sort key. Choose one view per selected group using a separate key. Draw numbers start at zero. Group order is independent of row order and the number of views. The fixture generator has its own fixed seed.
3. Take the first 1, 2, 3 and 5 external examples per class. Reuse these nested selections across all heads. A five-shot fit uses 30 examples. The distinct-support count compares unordered sets of row IDs across draws.
4. For the five-shot substitution, replace the fifth external example simultaneously for each class with local support. Keep the first four examples fixed. Use the same local choice in the two-shot comparison, replacing the second example. All other support rows stay unchanged.
5. Refit every head and data-dependent transform from scratch on each selected support set. Keep the query rows and order fixed. With 50 draws, three classifiers and six training conditions the experiment makes 900 fits.

## Frozen-feature classifiers

All three methods start from the unit vector $u=x/\lVert x\rVert_2$. Scores are uncalibrated. Higher scores win and exact ties use lexical label order.

| Method | Training | Score for class $c$ |
| --- | --- | --- |
| CL2N | Subtract the overall support mean $m$ from each $u$, then normalize again to get $z$. Average the $z$ vectors in class $c$ to get $p_c$. | $-\lVert z-p_c\rVert_2^2$, with the same $m$ applied to the query |
| Cosine | Normalize each class mean of the original unit vectors to get $v_c$. | $u^\top v_c$ |
| Linear | Fit multinomial logistic regression with an unpenalized intercept. | $w_c^\top u+b_c$ |

CL2N leaves the class means at their resulting lengths. A centered zero vector or a canceled cosine prototype maps to zero. A local replacement can change the global CL2N mean and all decision boundaries. Even classes with identical support may therefore gain or lose correct predictions.

The [linear solver](../src/heads.mjs) minimizes summed multiclass cross-entropy plus $\tfrac{1}{2}\lVert W\rVert_F^2$ (fixed $C=1$). It starts at zero and uses gradient descent with directional backtracking. A gradient norm of at most $10^{-7}$ signals convergence. The solver raises an error on failure. This small reference implementation favors inspection over large-scale throughput.

## Reading the results

The primary quantity is the **five-shot CL2N change in macro recall on classes with local replacements and queries**. For each draw, compute the proportion ranked first within each affected class and take the unweighted class mean. Subtract the external mean from the swap mean, then average these paired differences across draws. Multiply by 100 for percentage points. In the fixture there are four affected classes and 36 corresponding queries.

- The external learning curve reports top-1 and top-3 fractions across all queries, and macro recall over all represented classes.
- Each comparison also reports the change in overall top-1 accuracy and the mean number correct per class under each condition. The denominator for each class stays fixed across draws.
- Each survey is scored alone and with that survey omitted. The `missing` list flags affected labels that disappear from a subset. Empty contrasts have a null delta. Omitting a survey only changes scoring.
- Standard deviations use the population formula across draws. They describe sensitivity to support selection. They are unsuitable for estimating uncertainty across independent field campaigns.

## Replay a fit

After `node src/run.mjs --out run-example`, open `summary.json` for the source, data and draw digests, Node version, settings and ordered query IDs. The source digest covers the seven runtime modules in the order defined in [run.mjs](../src/run.mjs) with line endings normalized to LF. The fixture and draw digests cover the exact bytes of those two files.

Each line of `draws.jsonl` describes a single fit. The integers in `ranks` give the one-based position of the true class for the corresponding entry in `queryIds`. For example, a rank of 2 is a top-3 success and a top-1 miss. The [end-to-end test](../test/cli.test.mjs) reconstructs all 18 fits of draw 17 from the saved synthetic rows and checks their ranks. No parameters need to be downloaded or stored.

## Moving to images

For the next benchmark, freeze the encoder revision, crop recipe and permitted image cohort. Cache each embedding once and log the extraction cost separately from classifier fitting. Establish identities and linked encounters before splitting. Lock the label roster, support policy and scoring method before viewing results. Keep a separate untouched test cohort.

Compare verification quality, image quality and class coverage across sources. A paired swap tests the combined change of source and example. A geographic explanation would need stronger controls. Evaluate imbalance separately on the full uneven training pool, where weighting by class and encounter can actually change the fit.
