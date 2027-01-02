"""The strategies kept each month and when they spoke, for a check without prices. python3 rules.py <data dir> <months dir> <rules.csv> <hours.csv>

hours.csv: the moments of triples_dir10/all in the top fifth of confidence, numbered. rules.csv: month, side, three conditions and the
numbers of the hours at which all three held, empty if none. Condition c is column c // 6 of columns.txt (counted from 0) and kind c % 6:
high, low, above 0, below 0, rising, falling."""
import csv
import sys

import numpy as np

from evaluate import START, decide
from sure import load, surest


def main(data, months, rules, hours):
    z, runs, rows, month, _ = load(data, months)
    high = surest(np.concatenate(decide("all", "triples_dir10", runs, z)), month, 0.2)
    number = np.cumsum(high) - 1
    when = z["at"][rows].astype("datetime64[ms]").astype("datetime64[m]")
    with open(hours, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["hour", "utc"])
        w.writerows(enumerate(map(str, when[high])))
    kept = active = 0
    with open(rules, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["month", "side", "a", "b", "c", "hours"])
        for m in range(START, len(runs)):
            here, r = month == m, runs[m]
            for side in (1, -1):
                on = np.unpackbits(r[f"triples_dir10_{side}_on"], axis=1)[:, : here.sum()].astype(bool)
                for members, row in zip(r[f"triples_dir10_{side}_members"], on):
                    spoke = number[here][row & high[here]]
                    w.writerow([when[here][0].astype("datetime64[M]"), side, *members, " ".join(map(str, spoke))])
                    kept, active = kept + 1, active + len(spoke)
    print(f"{high.sum()} hours, {kept} rule-months, {active} activations")


if __name__ == "__main__":
    main(*sys.argv[1:5])
