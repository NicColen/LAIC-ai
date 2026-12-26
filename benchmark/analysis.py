"""Paired learning curves from the v0.2 evaluator's one-based true-class ranks."""
from collections import Counter, defaultdict
from statistics import mean, pstdev


def learning(records, labels, heads, shots, draws):
    by_class = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)
    if not labels or 1 not in shots or 5 not in shots or min(map(len, by_class.values())) < 2:
        raise ValueError("Require at least two queries per class and budgets 1 and 5")
    indexed = {}
    for r in records:
        key = (r["head"], r["draw"], r["shots"])
        ranks = r["ranks"]
        if (key in indexed or r["condition"] != "external" or len(ranks) != len(labels)
                or any(type(k) is not int or not 1 <= k <= len(by_class) for k in ranks)):
            raise ValueError("Invalid or unpaired predictions")
        indexed[key] = [int(rank == 1) for rank in ranks]
    if set(indexed) != {(head, i, k) for head in heads for i in range(draws) for k in shots}:
        raise ValueError("Incomplete paired draws")

    def macro(values, drop=None):
        return mean(mean(values[i] for i in indices if i != drop) for indices in by_class.values())

    results = {}
    for head in heads:
        curves = {k: [macro(indexed[head, d, k]) for d in range(draws)] for k in shots}
        differences = [a - b for a, b in zip(curves[5], curves[1])]
        # Each query represents a different observer. Average within query before
        # deleting queries so repeated draws never count as new observers.
        effect = [mean(indexed[head, d, 5][i] - indexed[head, d, 1][i] for d in range(draws))
                  for i in range(len(labels))]
        deletions = [macro(effect, i) for i in range(len(labels))]
        per_species = {
            label: {str(k): mean(indexed[head, d, k][i] for i in ids for d in range(draws))
                    for k in shots} for label, ids in by_class.items()
        }
        results[head] = {
            "curve": {str(k): {"mean": mean(values), "sd": pstdev(values)} for k, values in curves.items()},
            "fiveMinusOne": mean(differences), "pairedSD": pstdev(differences),
            "wins": sum(x > 1e-12 for x in differences),
            "ties": sum(abs(x) <= 1e-12 for x in differences),
            "losses": sum(x < -1e-12 for x in differences),
            "leaveOneQueryOut": [min(deletions), max(deletions)], "recall": per_species,
        }
    return {"queries": dict(Counter(labels)), "draws": draws, "heads": results}
