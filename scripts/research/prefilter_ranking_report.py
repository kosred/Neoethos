"""Reads two sets of prefilter score tables (positive_control with RANKING_SEEDS) and judges the over-error score.

python3 scripts/research/prefilter_ranking_report.py <original dir> <mirrored dir> <out dir>

The gates were agreed in PR #62, reviews 6525623228 and 6525707590, before any table on real prices:
oracle kept, noisy 0.1 kept with at least 16 of 20 seeds, random kept with at most 4 of 20. "Kept" means a leading
place by score alone, before quotas and templates. In the mirrored run every bar that closes after Stage 1 is changed:
planted digests, scores, rows and membership must be the same to the last bit, or the run fails. It fails too when
the two inputs.json do not show the same program, settings, files and closed bars with the exact mirror after them.
Exit code 0 is a PASS, 1 a FAIL.
"""

import csv
import json
import sys
from hashlib import sha256
from pathlib import Path

RANKINGS = {"now": "ranking_default", "over_error": "ranking_over_error"}
CONTROLS = {"oracle-1": 1, "noisy-0.1": 20, "noisy-0.05": 20, "random-0": 20}


def load(folder):
    """{tag: (planted name, digest, {ranking: rows})}, in the order of the run."""
    out = {}
    for line in (Path(folder) / "planted.txt").read_text().splitlines():
        tag, name, digest = line.split()
        if tag in out:
            raise ValueError(f"{tag} was written twice")
        table = json.loads((Path(folder) / f"{tag}-prefilter-ranking.json").read_text())
        out[tag] = (name, digest, {k: table[v] for k, v in RANKINGS.items()}, table["label_horizon_bars"])
    return out


def same_past_mirrored_future(original, mirrored):
    """What keeps the two folders from being an original and its exact mirror."""
    a, b = [json.loads((Path(folder) / "inputs.json").read_text()) for folder in (original, mirrored)]
    if (a.pop("suffix_probe"), b.pop("suffix_probe")) != ("none", "exact"):
        yield "the two folders are not a run on the prices as they are and one with SUFFIX_PROBE=exact"
    left, right = a.pop("bars"), b.pop("bars")
    if any(set(part) != {"H1", "H4", "D1"} for part in (left, right, a["csv_sha256"], b["csv_sha256"])):
        yield "a receipt does not list H1, H4 and D1"
        return
    if a != b:
        yield "the two runs did not have the same program, settings, files and Stage 1"
    for tf in left:
        if left[tf]["closed_sha256"] != right[tf]["closed_sha256"]:
            yield f"{tf}: the bars that closed inside Stage 1 differ"
        if not left[tf]["later"] or left[tf]["later_sha256"] == right[tf]["later_sha256"]:
            yield f"{tf}: no later bar changed"
        if left[tf]["later_mirrored_sha256"] != right[tf]["later_sha256"]:
            yield f"{tf}: the later bars are not the exact mirror"
    columns = [(Path(folder) / "stage1-columns.txt").read_bytes() for folder in (original, mirrored)]
    if columns[0] != columns[1]:
        yield "a feature column changed inside Stage 1"


def finite(row):
    return isinstance(row["score"], float)  # state families and unranked columns are written as null


def place(rows, name):
    """Place among the columns with a score of their own, from 1."""
    names = [r["name"] for r in rows if finite(r)]
    return names.index(name) + 1 if name in names else None


def judge(original, mirrored):
    seeds = [f"{c}-s{s}" for c, n in CONTROLS.items() for s in range(n)]
    if list(original) != seeds or list(mirrored) != seeds:
        raise ValueError("a control or a seed is missing")
    problems, table, others = [], [], set()
    for tag in seeds:
        name, digest, rankings, horizon = original[tag]
        if mirrored[tag] != original[tag]:
            problems.append(f"{tag}: not the same after the later prices were mirrored")
        for ranking, rows in rankings.items():
            row = next(r for r in rows if r["name"] == name)
            rest = [(r["name"], r["score"], r["rows"]) for r in sorted(rows, key=lambda r: r["index"]) if r["name"] != name]
            others.add((ranking, sha256(json.dumps(rest).encode()).hexdigest()))
            if row["forced"] or row["timeframe_group"] != 0 or row["purged"]:
                problems.append(f"{tag}: {name} does not compete by score")
            table.append({
                "control": tag.rsplit("-s", 1)[0], "seed": int(tag.rsplit("-s", 1)[1]), "ranking": ranking, "column": name,
                "digest": digest, "score": row["score"], "rows": row["rows"], "place": place(rows, name),
                "scored": sum(map(finite, rows)), "places": sum(r["competitive"] for r in rows),
                "competitive": row["competitive"], "kept": row["kept"], "horizon": horizon,
            })
    if len(others) != len(RANKINGS):
        problems.append("the score of a column that was not planted moved between controls")
    noise = {t["digest"] for t in table if t["control"] == "random-0"}
    if len(noise) != CONTROLS["random-0"]:
        problems.append(f"{len(noise)} different noise columns instead of {CONTROLS['random-0']}")
    return problems, table


def main(original, mirrored, out):
    receipts = list(same_past_mirrored_future(original, mirrored))
    original, mirrored, out = load(original), load(mirrored), Path(out)
    problems, table = judge(original, mirrored)
    problems = receipts + problems
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ranking_seeds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    name, _, rankings, horizon = original["random-0-s0"]
    now, over = [{r["name"]: r for r in rankings[k]} for k in RANKINGS]
    with open(out / "ranking_columns.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["column", "timeframe_group", "forced", "planted", "rows", "now", "over_error", "now_competitive", "over_error_competitive", "now_kept", "over_error_kept"])
        for r in sorted(now.values(), key=lambda r: r["index"]):
            o = over[r["name"]]
            writer.writerow([r["name"], r["timeframe_group"], r["forced"], r["name"] == name, r["rows"], r["score"], o["score"], r["competitive"], o["competitive"], r["kept"], o["kept"]])
    kept = lambda control, ranking, key="competitive": [t[key] for t in table if t["control"] == control and t["ranking"] == ranking]
    print(f"planted in {name}, trades held at most {horizon} bars, {table[0]['scored']:,} scored columns, places by score: now {kept('random-0', 'now', 'places')[0]}, over error {kept('random-0', 'over_error', 'places')[0]}")
    for control, n in CONTROLS.items():
        a, b = kept(control, "now"), kept(control, "over_error")
        places = [sorted(kept(control, k, "place"))[n // 2] for k in RANKINGS]
        final = [sum(kept(control, k, "kept")) for k in RANKINGS]
        print(f"  {control:10s} kept now {sum(a):2d}, over error {sum(b):2d} of {n:2d}; won {sum(y and not x for x, y in zip(a, b))}, lost {sum(x and not y for x, y in zip(a, b))}; in the final vocabulary {final[0]} and {final[1]}; middle place {places[0]} and {places[1]}")
    lead = [{r["name"] for r in rankings[k] if r["competitive"]} for k in RANKINGS]
    rows = [sorted(r["rows"] for r in rankings[k] if r["competitive"]) for k in RANKINGS]
    daily = [sum(r["name"].startswith("D1_") for r in rankings[k] if r["competitive"]) for k in RANKINGS]
    most = max(rows[1])
    print(f"  leading columns in both lists: {len(lead[0] & lead[1])}. From D1: now {daily[0]}, over error {daily[1]}")
    print(f"  leading columns with under a tenth of the {most:,} rows: now {sum(r < most / 10 for r in rows[0])}, over error {sum(r < most / 10 for r in rows[1])}; under half: {sum(r < most / 2 for r in rows[0])} and {sum(r < most / 2 for r in rows[1])}")
    gates = {
        "oracle kept": all(kept("oracle-1", "over_error")),
        "noisy 0.1 kept with at least 16 of 20 seeds": sum(kept("noisy-0.1", "over_error")) >= 16,
        "random kept with at most 4 of 20 seeds": sum(kept("random-0", "over_error")) <= 4,
        "nothing depends on prices after Stage 1, and every table is sound": not problems,
    }
    for gate, ok in gates.items():
        print(f"  {'ok    ' if ok else 'FAILED'} {gate}")
    for problem in problems[:20]:
        print(f"    {problem}")
    print("PASS" if all(gates.values()) else "FAIL")
    return all(gates.values())


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:4]) else 1)
