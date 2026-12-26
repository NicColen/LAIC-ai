# Where should six more observations go?

**Exploratory protocol.** We start with two observations for each of six species. With room for six more, should we distribute them equally, concentrate on the weakest species, or look for different views within each species?

The primary outcome is the paired change in CL2N macro recall against uniform allocation. The two comparisons are fixed before running this analysis. The earlier [learning curves](waterbirds.md) were already known, so these results are exploratory. Confirmation requires new queries.

## What the budget buys

All three policies have the same **18 training observations**, including the 12 used to initialize them. The [fixed public cohort](../benchmark/waterbirds-v1.json) contains 48 candidate photographs and 48 held-out queries from 96 iNaturalist observer accounts. Each species has eight candidates and eight queries. No photos, features or judgments from company records enter the experiment.

The candidates already carry species labels. The budget represents which observations a team would select from an indexed archive for training or additional review. It assumes accurate candidate groupings and equal per-photo review cost. It does not include the cost of discovering species in an unlabeled stream. The diversity rule inspects all 48 candidate embeddings. The other two rules need only the 18 selected embeddings. In this implementation every arm reuses the same feature bundle, so all 96 photographs are encoded just once.

## Selection rules

Use the original 50 support draws with seed 42. In each draw, the first two observations in each species' seeded order form a shared starting set of 12.

| Policy | Extra slots | Which examples? |
| --- | --- | --- |
| Uniform | One per species | The next example in each seeded order |
| Targeted | Two each for three species, zero for the others | The next two examples for each prioritized species |
| Diverse | One per species | The remaining view whose nearest starting view of that species is farthest away in cosine distance |

For the **targeted** policy, hold out each of the 12 starting examples once. For every prediction, refit the overall center, normalization and CL2N class prototypes using only the other 11. Rank species by decreasing number of mistakes on their two withheld examples. Within a tie, prioritize smaller mean margins. A margin is the true-class score minus the best competing score. Exact ties use a seeded hash. Only the initial 12 labels and their embeddings inform this ranking. Previous query performance never determines a species' priority.

For the **diverse** policy, the six candidates remaining in each class compete using their unit-normalized frozen image embeddings. Select the smallest maximum similarity to the two starting observations. Break ties using the seeded order. This picks unusual views, which can also include noise or irrelevant backgrounds.

## Controls and interpretation

- Fit all three heads independently on each chosen set and score the same 48 queries. The original evaluator's three-shot selections and query ranks must match the uniform arm in all 150 draw/head combinations.
- To separate targeting from unequal class sizes, average CL2N performance over all 20 ways to give four examples to three classes and two to the others, using the same seeded prefixes. This is the exact mean for a random choice of priority classes. It is a diagnostic. The allocator never sees these scores.
- Report mean recall, standard deviation over support draws, paired changes, wins/ties/losses and per-species effects. Omit one query at a time and recompute the class denominators for a sensitivity range. These diagnostics describe this small panel. They cannot estimate variation across new surveys.
- Equal per-example fitting means class size can influence the global center and logistic intercepts. Both the location of extra examples and the induced class imbalance are part of the targeted intervention.

## Replay

First follow the [public benchmark instructions](waterbirds.md#reproduce-the-experiment) through the `python -m benchmark.run` step. With those same verified features, run the following from the repository root. Use a new output directory each time.

```sh
node benchmark/allocate.mjs runs/waterbirds runs/allocation
node --test
```

The [allocator](../src/allocation.mjs) produces one trace per draw. The [runner](../benchmark/allocate.mjs) verifies the cohort and uniform baseline, then saves the aggregate comparison to `summary.json`. The local `draws.jsonl` includes initial and selected IDs, the support-only ranking, query ranks and random-allocation mean. The query order and run-specific digests are in `inputs.json`. Only aggregate results belong in the public report.
