# How much does the second observation help?

**Five shots improved mean per-species recall by 11.50 percentage points over one shot.** The biggest step came from adding the second observation. It accounted for 7.79 points, about 68% of the gain. Going from two shots to five added another 3.71 points. These are results for this six-species public pilot.

[First run](https://github.com/NicColen/LAIC-ai/actions/runs/51974258381) · [Fixed sample](../benchmark/waterbirds-v1.json) · [Aggregate measurements](../benchmark/results.json) · [Protocol before scoring](https://github.com/NicColen/LAIC-ai/blob/27c6ba6e589be612db37eded4c52a103a0a8d858/docs/waterbirds.md)

![Mean recall for three classifiers at four support budgets](../examples/waterbirds.svg)

## Results on public photographs

Each shot adds one observation per species. The four training budgets use 6, 12, 18 and 30 photographs from a pool of 48. The same 48 queries were held out for all 50 draws. The table gives the mean of the six species recalls, with each species weighted equally.

| Classifier | 1 shot | 2 shots | 3 shots | 5 shots | 5 − 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CL2N (primary) | 84.33% | 92.13% | 93.04% | 95.83% | +11.50 pp |
| Cosine prototype | 83.13% | 91.79% | 94.21% | 96.00% | +12.88 pp |
| Logistic regression | 84.00% | 91.83% | 92.92% | 94.17% | +10.17 pp |

**The first image mattered.** CL2N recall varied across draws with a standard deviation of 9.29 pp at one shot, 2.90 at two, 2.45 at three and 1.67 at five. Five shots beat one in 46 paired draws, tied twice and lost twice. The standard deviation of the paired gain was 9.62 pp. Omitting any one query left the mean gain between 10.58 and 12.01 pp. These sensitivity checks do not estimate uncertainty across new sites.

### Which species benefited?

| Species | 1-shot CL2N | 5-shot CL2N | Change |
| --- | ---: | ---: | ---: |
| [Great Blue Heron](https://www.inaturalist.org/taxa/4956) | 67.50% | 93.50% | +26.00 pp |
| [Green Heron](https://www.inaturalist.org/taxa/5020) | 80.25% | 100.00% | +19.75 pp |
| [Great Egret](https://www.inaturalist.org/taxa/144455) | 71.25% | 84.50% | +13.25 pp |
| [Mallard](https://www.inaturalist.org/taxa/6930) | 90.75% | 97.50% | +6.75 pp |
| [Canada Goose](https://www.inaturalist.org/taxa/7089) | 97.50% | 100.00% | +2.50 pp |
| [Snowy Egret](https://www.inaturalist.org/taxa/4940) | 98.75% | 99.50% | +0.75 pp |

There are just eight queries per species. A perfect mean means the classifier got those eight photographs right across the sampled supports. It does not imply reliable recognition of that species in general. The next question is whether adding a second observation to the weakest classes first would help more than allocating the same budget uniformly. That strategy needs a separate development set for identifying weak classes and new held-out queries for evaluation.

## Reproduce the experiment

Start in the repository root with the [v0.2 dependencies and pinned model](frozen-features.md#quick-start) installed. Use a fresh output directory. Network access is required to verify the public records and fetch the selected photographs. No iNaturalist login is required.

```sh
python -m bioclip fetch checkpoints/bioclip2.safetensors
python -m benchmark.waterbirds runs/waterbirds
python -m benchmark.run runs/waterbirds checkpoints/bioclip2.safetensors
node benchmark/figure.mjs runs/waterbirds/results/learning.json > runs/waterbirds/curve.svg
```

The [first command after the model download](../benchmark/waterbirds.py) verifies the current observation labels, CC0 status and unique observer accounts, checks photo bytes against the fixed sample, and writes the manifest. If a record changes or becomes unavailable, it stops. The [runner](../benchmark/run.py) checks the manifest against the sample, extracts features, and scores the paired support draws. [The analysis](../benchmark/analysis.py) recomputes macro recall from the saved ranks and cross-checks the Node output. Compare `runs/waterbirds/results/learning.json` to the aggregate measurements linked above. The command without an argument, `node benchmark/figure.mjs`, renders the checked-in results without downloading images.

For the first run, preflight and model loading took 6.36 seconds combined, encoding and writing 96 embeddings took 42.27 seconds, and the 600 fits plus sampling and scoring took 10.93 seconds on a GitHub-hosted CPU runner. These are single-run timings excluding downloads. Changes in platform or numerical libraries may affect results.

## Provenance

[iNaturalist Licensed Observation Images](https://registry.opendata.aws/inaturalist-open-data/) was accessed on 26 December 2026. Thank you to the iNaturalist community and observers who dedicated these records and photos under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The snapshot records numeric IDs and content hashes. Look up each source at `https://www.inaturalist.org/observations/{observation}` or `https://www.inaturalist.org/photos/{photo}`. No photo files, embeddings, observer profiles or location fields are bundled.

## Fixed protocol

How much does recognition improve when the training budget grows from one to five observations per species? The primary outcome is five-shot minus one-shot **CL2N macro recall** on the same held-out queries, averaged over 50 paired support draws. The label list and scoring rule are set before observing classifier output.

## Sampling

Select six familiar waterbirds from [iNaturalist Open Data](https://registry.opendata.aws/inaturalist-open-data/). The roster includes Mallard, Canada Goose, Great Blue Heron, Great Egret, Snowy Egret and Green Heron. Using a mix of related and visually distinctive species makes the task sensitive to both subtle and broad differences. This handpicked roster limits generalization.

- Use exact species-level matches and research-grade records. Check [both observation and photo licenses](https://help.inaturalist.org/en/support/solutions/articles/151000173511) for CC0. Choose the first eligible JPEG or PNG per observation and retrieve the [medium image from AWS](https://github.com/inaturalist/inaturalist-open-data). Keep images and embeddings local to the run.
- Require an observation date from 1 September 2025 through 30 June 2026 and an upload from September 2025 onward. The date filter reduces possible overlap with [BioCLIP 2 pretraining](https://arxiv.org/abs/2505.23883). It cannot rule out reused images or incorrect dates.
- Initial selection uses up to three pages of 200 records per species in ascending ID order. Stop after a short page or 32 eligible observers. Order species by increasing eligible observer count, breaking ties by taxon ID. Order observations by a fixed hash within species. Take eight supports then eight queries, skipping used observers, photo IDs and repeated decoded images. Every observer account contributes at most one photo to the entire panel.
- Save observation IDs, photo IDs, taxon IDs, split and SHA-256 before scoring. A replay must pass current eligibility checks and match the image bytes. No silent replacements.

## Analysis

Use the [frozen feature pipeline](frozen-features.md) on full photographs. The preprocessing center crop can miss small or off-center birds. Each observation has one query or support image. The older manifest field `local` on queries identifies the evaluation role only. All photographs come from the same public source. There is no company data and no source substitution.

Use seed 42 and nested 1/2/3/5-shot draws. Compare centered prototypes, cosine prototypes and logistic regression, fitting only on support. Average recall across species. Report paired changes, population standard deviations across draws and the range after removing one query at a time. The draws vary support choice, while query deletion probes sensitivity to the particular evaluation photos. Neither supplies independent field trials.

A distinct observer ID does not guarantee a distinct animal, site or photographer. Labels are community identifications. Multiple subjects, erroneous IDs and near duplicates can remain. These are exploratory closed-set results for the sampled images. No deployment or regional accuracy is implied.
