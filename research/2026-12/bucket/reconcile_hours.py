"""Reconcile already published EURUSD counts. No fitting, simulation or raw inputs."""
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

CELLS = (("triples_dir10", "all"), ("pairs_dir10", "proven"))


def reconcile(folder):
    def read(name):
        with (folder / name).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    table, ledger = read("table.csv"), read("ledger.csv")
    totals = {}
    for b, way in CELLS:
        def match(row):
            return (row["bucket"], row["way"]) == (b, way)

        cells = sorted((int(r["confidence_fifth"]), int(r["n"]), Fraction(r["value"]))
                       for r in table if match(r) and r["what"] == "direction")
        if [q for q, _, _ in cells] != [1, 2, 3, 4, 5]:
            raise ValueError("Missing or repeated fifth")
        hits = []
        for _, n, pct in cells:
            count = n * pct / 100
            if abs(count - round(count)) > Fraction(1, 10**8) or not 0 <= round(count) <= n:
                raise ValueError("Cannot recover an integer from the published precision")
            hits.append(round(count))
        rows = [r for r in ledger if match(r)]
        if len({r["utc"] for r in rows}) != len(rows):
            raise ValueError("Duplicate selected hour")
        counts = Counter(r["path_10_10"] for r in rows)
        high = cells[-1][1]
        if (counts["target"], counts["target"] + counts["stop"]) != (hits[-1], high):
            raise ValueError("Top fifth and ledger disagree")
        totals[b] = (sum(n for _, n, _ in cells), high, hits[-1], sum(hits[:-1]))
    return totals


if __name__ == "__main__":
    result = reconcile(Path(__file__).parent)
    lower_bound = max(x[0] for x in result.values())
    for name, (voted, high, correct, other) in result.items():
        print(name, "clear with vote and threshold", voted, "high", high,
              "high right", correct, "lower four right/wrong", other, voted-high-other,
              "minimum clear hours outside high", lower_bound-high,
              "high right / all clear at most (exact)", f"{correct}/{lower_bound}")
