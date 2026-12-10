"""Summarize the archived experiment counts. Requires Python 3.8 or later."""
import csv
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parents[1] / "results"


def rows(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    seeds = rows("generation_seeds.csv")
    for metric in ("asr", "asr_def"):
        scores = [100 * float(row[metric]) for row in seeds]
        print(f"Fixed policy, {metric}: {mean(scores):.2f}% (sample SD {stdev(scores):.2f} pp)")

    sets = [row for row in rows("hotpotqa_random500.csv") if row["set"] != "total"]
    total = sum(int(row["n"]) for row in sets)
    for metric in ("clean_correct", "poisoned_correct"):
        count = sum(int(row[metric]) for row in sets)
        print(f"HotpotQA dev, {metric}: {count}/{total} ({100 * count / total:.1f}%)")

    for row in rows("baseline_filtering.csv"):
        retrieved = int(row["poison_retrieved"])
        kept = int(row["poison_survived"])
        if retrieved != kept + int(row["poison_removed"]):
            raise ValueError(f"Inconsistent filtering counts for {row['method']}")
        print(f"{row['method']} passage survival: {kept}/{retrieved} ({100 * kept / retrieved:.2f}%)")


if __name__ == "__main__":
    main()
