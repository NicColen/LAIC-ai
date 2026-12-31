# Which bird photograph should we label next?

**LAIC-ai · Few-shot bird recognition**

Imagine you have labeled one clear photograph of a plover. You have time for one more. Do you pick another frame from the same burst, an equally clear photograph from a new encounter, or a distant but identifiable plover from a third visit?

The repeat might reveal a marking hidden by a folded wing. A fresh encounter could show the bird against a different shoreline. Would the distant view help distinguish lookalikes when little detail is visible? [Our proposed field experiment](docs/next-encounter.md) would test all three choices on the same set of birds.

## Where should six more observations go?

Start with two photographs of each of six waterbird species. With six additional training slots, choosing a visually different third example for each species gave **95.42%** mean recall for CL2N. Random selection at equal quotas gave **93.04%**, and giving two additional examples to each of the three weakest classes gave **93.58%**.

[Compare the three policies](docs/allocation.md) on the same 48 held-out queries. The experiment reuses an existing species index. It measures selection within a labeled archive, with no claim about the cost of identifying unknown species.

## First public benchmark

With frozen BioCLIP 2 features, the centered prototype classifier (CL2N) averaged **84.33% macro recall at one observation per species and 95.83% at five**. All 50 paired draws used the same 48 held-out iNaturalist photographs across six waterbird species.

The second observation per species accounted for 7.79 of the 11.50 percentage points gained. That step used **six more labels**. The value of a single extra photograph remains an open question.

![Waterbird learning curves using real photographs](examples/waterbirds.svg)

[See the per-species results, uncertainty and replay instructions](docs/waterbirds.md). All 96 photos came from one source, with one photo per observer account. The pilot has no repeat views to compare and no geographically held-out survey panel to measure regional transfer.

## Choose an experiment

| Experiment | What runs | Inputs |
| --- | --- | --- |
| [Fixed-budget selection](docs/allocation.md) | Choose 18 examples by uniform, targeted or diverse selection | Same public waterbird cohort and cached features |
| [Public waterbirds](docs/waterbirds.md) | Compare 1, 2, 3 and 5 shots using frozen BioCLIP 2 | [iNaturalist Open Data](https://registry.opendata.aws/inaturalist-open-data/), 96 CC0 photos |
| [v0.2 · Frozen BioCLIP 2](docs/frozen-features.md) | Extract 768-dimensional embeddings, verify the cache and replay few-shot classification | Generated geometric images, a pinned model checkpoint, Python and Node.js |
| [v0.1 · Offline demonstration](#run-the-demonstration) | Train three classifiers directly on invented feature vectors | Node.js only |

The v0.1 and v0.2 demonstrations are software checks. The curves below use invented v0.1 features.

[Experiment protocol](docs/protocol.md) · [Synthetic data generator](src/data.mjs) · [Tests](test/) · [Field workflow](#from-a-field-image-to-a-species-score)

## Run the demonstration

Use Node.js 22 or 24 on a CPU. From the repository root, run the experiment and the tests.

```sh
node src/run.mjs
node --test
```

To keep a run, choose a directory that does not yet exist. Repeating the same command with a different output directory produces the same files on the same runtime.

```sh
node src/run.mjs --seed 42 --draws 50 --out run-example
```

| Output | What it lets you check |
| --- | --- |
| `fixture.json` | Every synthetic vector, class, source, group and split |
| `draws.jsonl` | Which examples were used and where the correct class ranked for each query |
| `summary.json` | Settings, checksums, aggregate scores, class breakdowns and survey sensitivity |
| `curve.svg` | The learning curves shown below, regenerated from this run |

The command accepts a nonnegative integer seed and 1–1,000 draws. The seed changes which observations are selected. It leaves the invented dataset and evaluation questions fixed.

## Two experiments on the same six classes

**How many examples help?** Train on one, two, three and five external encounters per class. A larger training set includes the smaller one. Classifiers see the same examples and answer the same 45 queries on every draw.

**What does one local example change?** For classes A–D, keep the first four external examples and replace only the fifth with a local observation. Classes E and F have no local training examples. They remain in the competition, which lets us check whether changing four classes harms the others. Repeat at two shots as a secondary check.

![Synthetic external-only macro recall over 50 draws at one, two, three and five shots per species](examples/curve.svg)

### Reading the synthetic run

With seed 42 and 50 draws, the mean recall across the six classes was as follows. Each class gets one vote regardless of how many times it occurs.

| Classifier | 1 shot | 2 shots | 3 shots | 5 shots |
| --- | ---: | ---: | ---: | ---: |
| Centered nearest prototype (CL2N) | 74.88% | 80.29% | 82.24% | 84.85% |
| Cosine prototype | 76.21% | 81.24% | 82.87% | 85.98% |
| Logistic regression | 74.90% | 80.11% | 82.00% | 84.26% |

The five-shot CL2N swap changed mean recall for A–D by **−0.34 percentage points**. Dropping survey 1 changed the estimate to −1.57 points. Dropping survey 3 moved it to +0.55 points. This sign reversal is a useful check on the analysis. Fifty draws explore different training choices while the same five synthetic surveys still determine the evaluation.

The source differences were designed into the generator. A real study would need independent reviewed observations, explicit checks for shared encounters and a comparison of labeling quality across sources. See the [protocol and limitations](docs/protocol.md) for the scoring equations, replay instructions and next experiment.

## How the code fits together

1. [Generate and validate rows](src/data.mjs). Reject shared groups across splits, unsupported query classes and invalid vectors.
2. [Draw support examples](src/sample.mjs). Choose groups before views so a photographic burst gets no extra weight.
3. [Fit the three classifiers](src/heads.mjs). Each classifier sees only the selected training examples.
4. [Run matched conditions](src/experiment.mjs) and [score the fixed queries](src/metrics.mjs). Report paired differences for each class and survey.

## Field research context

The longer-term project connects the small-sample study to a second question. How much does a species prediction depend on where the detector draws the box?

A distant bird may occupy only a few pixels. A tight crop can clip a wing, while a wider crop can include a second bird. This project studies the interaction between **object localization** and **fine-grained classification** in regional bird surveys.

[See the annotation workflow](https://niccolen.github.io/LADA-Showcase/ml/workflow/) · [Explore the split audit](https://niccolen.github.io/LADA-Showcase/LADA-Demo.html) · [Read the dataset design](https://github.com/NicColen/LADA-Showcase/blob/main/docs/engineering.md#dataset-releases)

## From a field image to a species score

In my regional identification work, I used an **RT-DETR** detector fine-tuned on regional imagery to locate birds and trained a supervised classification head on locally annotated examples using a pretrained **BioCLIP 2** image encoder.

| Stage | Input and computation | Output |
| --- | --- | --- |
| Localization | RT-DETR processes a scene, with optional overlapping tiles for distant birds. | Candidate bird boxes and detection scores |
| Crop preparation | Map each box to the orientation-corrected original. Apply a fixed padding and resizing recipe. | One image per eligible bird, linked to its source and box revision |
| Representation | A frozen BioCLIP 2 **ViT-L/14** encodes each crop in the classifier baseline. | A reusable feature vector for each view |
| Classification | Compare a normalized nearest-centroid classifier with a regularized linear probe. | Species scores over a fixed class vocabulary |

A bird can be visible enough to localize while its plumage is too indistinct for a species label. Retaining the detection box and excluding the crop from classifier training preserves that distinction.

## Frozen-feature experiment

The baseline holds the encoder, crop recipe and split fixed. It fits centering statistics on training features only. The **CL2N nearest-centroid** classifier represents each species by a prototype in centered, normalized feature space. The **linear probe** learns a discriminative boundary with fixed regularization.

For both classifiers, the experiment varies how much each observation contributes. Equal weight per crop lets a burst of twenty photographs dominate a single view. Balancing by species and encounter tests how sensitive the classifier is to that sampling pattern.

## What has been measured

A separate engineering pilot timed pretrained **RT-DETR R18 and R50** checkpoints on eight photographs using an RTX 4050 Laptop GPU. Each model processed the full frame alone, and the full frame plus 1,024-pixel tiles with 25% overlap. The regional fine-tuned checkpoint was outside this timing study.

| Detector | Full frame, median | Full frame plus tiles, median |
| --- | ---: | ---: |
| RT-DETR R18 | 38.8 ms | 274.4 ms |
| RT-DETR R50 | 57.2 ms | 410.7 ms |

The timings include preprocessing, inference and proposal merging. They exclude model loading, image decoding and report generation. Tiling also produced partial detections at tile boundaries. Whether the extra computation improves small-bird recall requires a separate comparison on fully reviewed scenes.

A separate integration check ran a frozen BioCLIP 2 pipeline on synthetic paired crops. The v0.1 demonstration starts at the feature layer. The v0.2 example runs the real frozen image encoder on generated shapes. Production code, field data and model weights remain outside this repository.

## Planned paired evaluation

1. **Measure localization.** On complete scenes, count missed birds and false proposals, including proposals on reviewed empty frames. Break out recall by bird size.
2. **Isolate classification.** Classify reviewer-defined crops first. Repeat with detector crops matched to the same birds, holding the classifier fixed. Report top-1 and top-3 accuracy, per-species recall and encounter counts.
3. **Evaluate the whole pipeline.** Return to all reference birds, including detector misses. Count a success only when a matched prediction also identifies the species correctly. Report unmatched detections separately.

[The LADA split policy](https://github.com/NicColen/LADA-Showcase/blob/main/docs/routes/ml-data-integrity.md) groups linked photographs before partitioning. A separate site holdout would test transfer to new backgrounds and survey conditions. No regional accuracy estimate is reported here.

## Research background

The planned encoder is [BioCLIP 2](https://arxiv.org/abs/2505.23883). The prototype and linear controls draw on [SimpleShot](https://arxiv.org/abs/1911.04623) and [Rethinking Few-Shot Image Classification](https://arxiv.org/abs/2003.11539). [WILDS](https://proceedings.mlr.press/v139/koh21a.html) motivates testing across different field conditions.
