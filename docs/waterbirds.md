# Public waterbird pilot · protocol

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
