# Which bird photograph should we label next?

**Regional field research · 1 · Proposed study**

[Project overview](../README.md) · [Published waterbird pilot](waterbirds.md)

## One label, three choices

Imagine a volunteer photographs a plover six times as it turns on a mudflat. One clear frame is already labeled. Two other visits each offer a photograph of the same species. The example is fictional.

| Next photograph | What the volunteer sees | Labeled photos / encounters |
| --- | --- | --- |
| A · Repeat view | Another sharp frame from the burst shows the bird in profile. | 2 / 1 |
| B · Clear new encounter | A plover on another visit is equally clear against a different background. | 2 / 2 |
| C · Distant new encounter | On a third visit the bird fills less of the frame. Reviewers can still distinguish it from a lookalike. | 2 / 2 |

**B versus A** asks whether a fresh encounter helps more than another clear view for the same labeling budget. **C versus B** asks whether a less detailed example helps on distant birds. It might instead obscure the very markings that separate two similar species. Both are hypotheses.

A well-photographed beach can supply hundreds of frames while a neighboring estuary contributes only a few sightings. Counting photographs alone hides that imbalance. Before choosing another plover, check whether a species from the second site has **no labeled example**. Its first example gives the visual classifier a new class. Testing whether an existing class improves requires keeping the competing species fixed.

## What the public pilot measured

The [published results](waterbirds.md#results-on-public-photographs) use 96 CC0 iNaturalist photographs, split equally between the pool of labeled examples (support) and the birds to identify (queries). Across 50 paired draws, the same 48 queries faced the same six candidate species.

| Observations per species | 1 | 2 | 3 | 5 |
| --- | ---: | ---: | ---: | ---: |
| [CL2N mean top-1 macro recall](../benchmark/results.json) | 84.33% | 92.13% | 93.04% | 95.83% |

The first step added one photograph **for each of six species**. The gain of 7.79 percentage points uses the unrounded means. The pilot included no plovers. Each observation and observer account contributed one photograph, so there is no within-burst comparison.

**Why regional transfer remains open.** The [sampling protocol](waterbirds.md#sampling) draws both pools from one source. Different accounts cannot establish different birds or sites. The [query label `local`](waterbirds.md#analysis) denotes a scoring role. To test geographic transfer we would need independently documented surveys in a region held out from support.

[PR #5](https://github.com/NicColen/LAIC-ai/pull/5) compares ways to allocate a fixed budget within a labeled archive. Here we hold the focal species and the extra label fixed and vary which encounter supplies it.

## Proposed paired experiment

**Build a survey panel.** Treat one documented site visit as a survey. Use licensed public photographs with linked burst frames and independently reviewed labels. Group duplicates and known repeats before splitting. Reserve entire surveys for queries and keep linked birds out of support. Count species, visits and independent encounters by region. Evaluate recognition on reviewed crops so a missed detection cannot masquerade as a classification error.

**Grade images blind.** Before assigning arms or seeing predictions, reviewers record the bird’s size in native pixels, visible markings, pose, blur, occlusion and label certainty. A large padded crop can still contain very little bird detail. Keep difficult but identifiable birds. Count unresolved identifications separately. Choose one query view per known individual in advance.

**Spend one label.** Start every arm with the same clear support photo. Add A, B or C with equal weight per photo. Match A and B on detail and source. For B and C, match the source and vary detail. Keep all other species’ support fixed. Record review time and unmatched cases. Lighting and pose can still differ between natural photographs.

**Trace a nested 1/2/3/5-encounter curve.** For each seeded draw, start with the common photo, add B, then extend that same sequence to three and five independent encounters, one view each. A still counts as one encounter. Repeat for each eligible focal species.

Keep the query birds and their order, candidate species including lookalikes, prompts, frozen BioCLIP 2 encoder and [crop preprocessing](frozen-features.md#how-features-are-made) identical across arms and budgets. Recompute the [CL2N center and prototypes](protocol.md#frozen-feature-classifiers) from each arm’s support alone. The shared center can change predictions for other species too.

**Use a constant zero-shot control.** Rank the same species text prompts for each query without support images or a fitted center. Save those rankings once. Verify the same queries and candidates before scoring each budget. The zero-shot curve must be flat. If it moves, stop and check the comparison. Even an unchanged model can look better if rare or difficult birds disappear.

### Who drops out?

| Comparison | Eligibility |
| --- | --- |
| One extra label | Use matched A/B pairs for the primary contrast. Compare all three options separately where C is available. |
| Fixed learning curve | Select focal species with at least five independent support encounters and held-out queries. Keep that same panel at all four budgets. Retain supported lookalikes as competitors even if they cannot supply five encounters. |
| Uneven regional coverage | Cap each species at its available encounters. Show the actual counts, including rare species excluded from the fixed curve. Report unsupported queries and first-label coverage separately. |

For each comparison and budget, publish counts of included and excluded species, birds and surveys with reasons. Set minimum numbers of matched pairs and independent surveys before scoring. Report sparse comparisons descriptively.

### What would change the next field visit?

The primary outcome is **B minus A in mean survey top-1 accuracy**. Within each survey, subtract A’s fraction of correctly identified birds from B’s. Average those differences equally across surveys, then across paired draws. Also report pooled accuracy with one vote per bird, macro recall, top-three accuracy and the birds gained or lost, including errors on lookalikes.

**Fictional example.** Suppose B rescues three birds in a survey of 30 and loses one in a survey of two. Pooled accuracy rises by **6.25 percentage points** (two extra correct out of 32). The changes by survey are +10 and −50 points, so the mean survey change is **−20 points**. A single large flock can change which choice appears to win.

Show each survey’s change and repeat the calculation leaving out one survey at a time. Report variation across support draws separately. A result driven by one visit calls for more independent surveys. If B helps consistently at similar review time, prioritize a fresh encounter. If C helps only on distant queries, seek verified examples under those conditions.
