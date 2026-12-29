"""Judges the full control runs of the repaired search. python3 scripts/research/ga_controls_report.py <runs dir> <out.csv>

<runs dir>/<arm>-<seed> and <arm>-<seed>-start (GENS=0) are OUT_DIRs of positive_control with OVER_ERROR=1, next to
<arm>-<seed>.log. Agreed in PR #62, reviews 6526334224, 6526573512 and 6526704906, before any of these runs:

* share: passed_quality strategies that read the planted column with a weight, either sign, against chance (mean number of
  columns a strategy reads over the size of the vocabulary). An empty pool is undefined and never a win.
* validity: the oracle above 5 times chance and in an exported strategy, 5 of 5 GA seeds.
* pass: noisy above chance and above the lucky noise, 5 of 5 pairs, and no exported strategy reads the lucky noise.
"""

import csv
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

ARMS, SEEDS = ("oracle", "noisy", "lucky"), range(5)
BARS = ("attempts", "months", "valid_ga", "luck_sharpe_per_month", "binding", "bar_pool", "bar_screen", "bar_ga", "bar_without_skill", "would_pass_without_skill")


def active(gene):
    sums = {}
    for name, weight in zip(gene["names"], gene["weights"]):
        sums[name] = sums.get(name, 0.0) + weight
    return [name for name, weight in sums.items() if abs(weight) > 1e-6]


def share(strategies, planted, size):
    """How many read the column, how many would by chance, and the ratio; None where nothing can be divided."""
    if not strategies:
        return 0, None, None
    uses, chance = sum(planted in s for s in strategies), sum(map(len, strategies)) / size
    return uses, chance, uses / chance if chance else None


def read(folder):
    only = lambda pattern: json.loads(next(folder.glob(pattern)).read_text())
    pool, genes, inputs = only("*-pool.json"), only("*-genes.json"), json.loads((folder / "inputs.json").read_text())
    log = re.sub(r"\x1b\[[0-9;]*m", "", folder.with_name(folder.name + ".log").read_text())
    start = re.search(r"the starting population, unscored.*?sha256=(\w+)", log)
    luck = next((line for line in log.splitlines() if "candidates that beat the best Sharpe" in line), "")
    bars = {k: (re.search(rf" {k}=(\"[^\"]*\"|\S+)", luck) or [None, ""])[1].strip('"') for k in BARS}
    stages = {s["name"]: s["count_out"] for s in only("*-funnel.json")["stages"]}
    planted, size = pool["planted"], len(pool["vocabulary"])
    return {
        "planted_kept": planted in pool["vocabulary"],
        "vocabulary": sha256(json.dumps(pool["vocabulary"]).encode()).hexdigest(),
        "start": start[1] if start else "",
        "receipt": {k: v for k, v in inputs.items() if k != "run"} | {"costs": pool["costs_sha256"], "over_error": pool["over_error_ranking"]},
        "candidates": share([active(g) for g in genes["candidates"]], planted, size),
        "candidates_n": len(genes["candidates"]),
        "pool": share([names for _, names in pool["pool"]], planted, size),
        "pool_n": len(pool["pool"]),
        "exported_n": len(genes["portfolio"]),
        "exported_uses": sum(planted in active(g) for g in genes["portfolio"]),
        "luck_passed": stages.get("passed_luck_test"),
        **bars,
    }


def main(runs, out):
    runs, problems, table = Path(runs), [], {}
    for arm in ARMS:
        for seed in SEEDS:
            run, start = read(runs / f"{arm}-{seed}"), read(runs / f"{arm}-{seed}-start")
            run["start_share"], run["start_n"] = start["candidates"], start["candidates_n"]
            table[arm, seed] = run
            if not run["planted_kept"]:
                problems.append(f"{arm} {seed}: the planted column is not in the vocabulary")
    receipts = [json.dumps({k: v for k, v in r["receipt"].items() if k != "ga"}, sort_keys=True) for r in table.values()]
    if len(set(receipts)) != 1:
        problems.append("program, settings, prices, costs or ranking differ between runs")
    for seed in SEEDS:
        for what in ("vocabulary", "start"):
            if len({table[arm, seed][what] for arm in ARMS}) != 1 or not table["oracle", seed][what]:
                problems.append(f"seed {seed}: the {what} differs between the arms or is missing")
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "ga_seed", "start_uses", "start_n", "candidates_use", "candidates_n", "pool_uses", "pool_n", "pool_chance", "pool_ratio",
                    "luck_passed", "exported_n", "exported_use", *BARS, "vocabulary_sha256", "start_sha256"])
        for (arm, seed), r in table.items():
            uses, chance, ratio = r["pool"]
            w.writerow([arm, seed, r["start_share"][0], r["start_n"], r["candidates"][0], r["candidates_n"], uses, r["pool_n"], chance, ratio,
                        r["luck_passed"], r["exported_n"], r["exported_uses"], *[r[b] for b in BARS], r["vocabulary"], r["start"]])
            text = "undefined" if ratio is None else f"{uses:5d} of {r['pool_n']:6d}, chance {chance:6.1f}, ratio {ratio:5.2f}"
            print(f"{arm:6s} seed {seed}: start {r['start_share'][0]:3d} of {r['start_n']}, pool {text}; past luck test {r['luck_passed']}, "
                  f"exported {r['exported_n']} ({r['exported_uses']} with it); bar {r['luck_sharpe_per_month']}, without skill {r['bar_without_skill']} "
                  f"would pass {r['would_pass_without_skill']}")
    ratio = lambda arm, seed: table[arm, seed]["pool"][2]
    beats = lambda a, b: a is not None and b is not None and a > b
    found = [beats(ratio("oracle", s), 5) for s in SEEDS]
    shipped = [table["oracle", s]["exported_uses"] > 0 for s in SEEDS]
    chance = [beats(ratio("noisy", s), 1) for s in SEEDS]
    lucky = [beats(ratio("noisy", s), ratio("lucky", s)) for s in SEEDS]
    clean = [table["lucky", s]["exported_uses"] == 0 for s in SEEDS]
    for text, won in (("validity: oracle above 5 times chance", found), ("validity: oracle in an exported strategy", shipped),
                      ("noisy above chance", chance), ("noisy above the lucky noise", lucky), ("lucky noise never exported", clean)):
        print(f"  {sum(won)} of 5  {text}")
    for problem in problems:
        print("  PROBLEM", problem)
    valid = not problems and all(found) and all(shipped)
    verdict = "PASS" if valid and all(chance + lucky + clean) else "FAIL" if valid else "NOT VALID"
    print(verdict)
    return verdict == "PASS"


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
