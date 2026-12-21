"""Recompute mean entity entropy without prompts, identities or API calls."""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
LABELS = ("positive", "negative", "neutral")


def entropy(counts):
    total = sum(counts)
    if min(counts) < 0 or total <= 0:
        raise ValueError("Counts must be nonnegative and nonempty")
    return -sum(c / total * math.log(c / total) for c in counts if c)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        n = int(row["entities"])
        if n < 1:
            raise ValueError("Expected positive entity multiplicity")
        h = entropy([int(row[label]) for label in LABELS])
        groups[row["model"], row["region"]].append((n, h))
    result = {}
    for key, items in groups.items():
        total = sum(n for n, _ in items)
        result[key] = (sum(n * h for n, h in items) / total, total)
    return result


def audit():
    with (ROOT / "sentiment_counts.csv").open(newline="") as f:
        scores = summarize(csv.DictReader(f))
    seen = set()
    with (ROOT / "regional_bias_results.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            model = row.pop("Model")
            for region, cell in row.items():
                key = model, region
                if not cell and key not in scores:
                    continue
                if not cell or key not in scores or not math.isclose(
                        scores[key][0], float(cell), abs_tol=1e-10, rel_tol=0):
                    raise ValueError(f"Mismatch for {key}: {scores.get(key)} vs {cell}")
                seen.add(key)
    if seen != set(scores):
        raise ValueError("Unmatched score rows")
    return scores


if __name__ == "__main__":
    scores = audit()
    print(len(scores), "observed cells,", sum(n for _, n in scores.values()), "model-entity observations")
