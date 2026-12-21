"""Optional local conversion of entity prediction exports to grouped counts."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from entropy_audit import LABELS


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def build(root, metadata):
    regions = {r["Name"].replace(" ", "_"): r["Region"] for r in rows(metadata)}
    models = {r["Model"] for r in rows(Path(__file__).with_name("regional_bias_results.csv"))}
    hist = Counter()
    ignored = 0
    for model in sorted(models):
        for path in (root / model).glob("*.csv"):
            if path.stem not in regions:
                continue
            counts = Counter((r.get("predicted_sentiment", r.get("sentiment", "")) or "").strip().lower()
                             for r in rows(path))
            values = tuple(counts.pop(label, 0) for label in LABELS)
            ignored += sum(counts.values())
            if sum(values):
                hist[(model, regions[path.stem], *values)] += 1
    if not hist:
        raise ValueError("No matching entity prediction files")
    return hist, ignored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "metadata", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    hist, ignored = build(args.root, args.metadata)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "region", *LABELS, "entities"])
        for key, n in sorted(hist.items()):
            writer.writerow([*key, n])
    print("Unrecognized or empty entries:", ignored)
