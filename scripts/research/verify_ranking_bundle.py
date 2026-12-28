"""Cross-check only the published ranking bundle at ca49bfed (EURUSD through 2024).

python3 -I verify_ranking_bundle.py /path/to/research/2026-12/ranking

Rebuild every ordered table from the random-0-s0 background plus a single
replacement per seed. The bundle contains one shared summary, not both raw
exports. Digest agreement cannot prove when the receipts were generated,
which binary ran, or whether the underlying inputs were actually transformed.
"""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

MODES = {"oracle-1": 1, "noisy-0.1": 20, "noisy-0.05": 20, "random-0": 20}
METHODS = {"now": "default", "over_error": "over_error"}
TAGS = [f"{mode}-s{i}" for mode, n in MODES.items() for i in range(n)]
BASE = ("column", "index", "stage1_sha256", "top_k", "horizon", "controls")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def receipts(root):
    pairs = [line.split() for line in (root / "runs.sha256").read_text().splitlines()]
    files = {path: h for h, path in pairs}
    check(len(files) == len(pairs) == 128, "manifest size or duplicate")
    receipts = []
    for side in ("original", "mirrored"):
        raw = (root / f"inputs_{side}.json").read_bytes()
        check(sha(raw) == files[f"real_{side}/inputs.json"], side)
        receipts.append(json.loads(raw))
    a, b = receipts
    check((a["suffix_probe"], b["suffix_probe"]) == ("none", "exact"), "probe")
    for key in ("config_sha256", "csv_sha256", "program_sha256", "stage1_rows"):
        check(a[key] == b[key], key)
    check(a["stage1_rows"] == [0, 7465], "fit")
    check(set(a["bars"]) == set(b["bars"]) == set(a["csv_sha256"]) == {"H1", "H4", "D1"}, "frames")
    for frame, x in a["bars"].items():
        y = b["bars"][frame]
        for field in ("closed", "closed_sha256", "later"):
            check(x[field] == y[field], (frame, field))
        check(x["later"] > 0 and x["later_sha256"] != y["later_sha256"]
              == x["later_mirrored_sha256"], frame)
    for name in ("planted.txt", "stage1-columns.txt"):
        check(files["real_original/" + name] == files["real_mirrored/" + name], name)
    # Whole files include a label census covering rows beyond the ranking window.
    for tag in TAGS:
        name = tag + "-prefilter-ranking.json"
        check(files["real_original/" + name] != files["real_mirrored/" + name], tag)


def reconstruct(columns, front, seed, slots, target):
    key = seed["ranking"]
    table = []
    for i, col in enumerate(columns):
        raw = seed["score"] if i == target else col[key]
        score = float(raw) if raw else None
        if score is not None:
            check(math.isfinite(score) and score >= 0 and int(col["rows"]) >= 30, i)
        # One fit window. Force-kept extras are fixed in the published baseline.
        forced = col["forced"] == "True"
        table.append(dict(index=i, name=col["column"], score=score, instability=0.0,
                          timeframe_group=int(col["timeframe_group"]), purged=False,
                          rows=int(col["rows"]), forced=forced, competitive=False,
                          kept=forced and col[key + "_kept"] == "True"))
    finite = [r for r in table if r["score"] is not None]
    finite.sort(key=lambda r: (-r["score"], r["index"]))
    for r in finite[:slots]:
        r["competitive"] = r["kept"] = True
    tail = [r for r in table if r["score"] is None and r["index"] not in front]
    ordered = [table[i] for i in sorted(front)] + finite + tail
    plant = table[target]
    winners = {r["index"] for r in finite[:slots]}
    cut = finite[slots - 1]
    result = dict(rank=finite.index(plant) + 1, score=plant["score"], rows=plant["rows"],
                  cutoff=[cut["score"], cut["index"]], slots=slots, scored=len(finite),
                  selected=plant["competitive"], kept=plant["kept"],
                  daily=sum(columns[i]["column"].startswith("D1_") for i in winners),
                  table_sha256=digest(ordered))
    return result, winners


def verify(root):
    receipts(root)
    report = json.loads((root / "recount.json").read_bytes())
    summary = digest({k: report[k] for k in BASE})
    check(summary == report["original_sha256"] == report["mirror_sha256"], "summary digest")
    check(set(report["controls"]) == set(TAGS), "roster")
    with (root / "ranking_columns.csv").open(newline="", encoding="utf-8") as f:
        cols = list(csv.DictReader(f))
    with (root / "ranking_seeds.csv").open(newline="", encoding="utf-8") as f:
        seeds = list(csv.DictReader(f))
    check(len(cols) == len({r["column"] for r in cols}) == 5638, "columns")
    check(len(seeds) == 122, "seeds")
    check(len({s["digest"] for s in seeds if s["control"] == "random-0"}) == 20, "noise")
    target, = [i for i, c in enumerate(cols) if c["planted"] == "True"]
    check(target == report["index"] == 640 and cols[target]["column"] == report["column"] == "rsi"
          and cols[target]["timeframe_group"] == "0" and cols[target]["forced"] == "False", "plant")
    states = {i for i, c in enumerate(cols) if c["column"].startswith(("regime_", "smc_", "session_", "fp_"))}
    front = {i for i in states if cols[i]["now_kept"] == "True"}
    slots = report["top_k"] + len(states) - len(front)
    check((report["top_k"], len(states), len(front), slots) == (240, 72, 69, 243), "budget")
    ranks, winners = {}, {}
    for seed in seeds:
        tag = seed["control"] + "-s" + seed["seed"]
        key = seed["ranking"]
        check((tag, key) not in ranks, "duplicate")
        saved = report["controls"][tag]
        check(seed["digest"] == saved["planted_sha256"] and seed["column"] == "rsi"
              and int(seed["horizon"]) == report["horizon"] == 35, tag)
        row, ids = reconstruct(cols, front, seed, slots, target)
        check(row == saved[METHODS[key]], (tag, key, "table"))
        check(row["rank"] == int(seed["place"]) and row["rows"] == int(seed["rows"]) == 7416
              and row["scored"] == int(seed["scored"]) == 3441 and slots == int(seed["places"])
              and str(row["selected"]) == seed["competitive"] == seed["kept"], (tag, key))
        ranks[tag, key], winners[tag, key] = row["rank"], ids
        if tag == "random-0-s0":
            check(all(str(i in ids) == c[key + "_competitive"] and
                      str(i in ids or (c["forced"] == "True" and c[key + "_kept"] == "True"))
                      == c[key + "_kept"] for i, c in enumerate(cols)), key)
            check(seed["score"] == cols[target][key], "background")
            print(key, "D1", row["daily"], "under half", sum(int(cols[i]["rows"]) < 3715 for i in ids))
    for tag in TAGS:
        check(len(winners[tag, "now"] & winners[tag, "over_error"]) == report["controls"][tag]["common"], tag)
    for mode, n in MODES.items():
        pairs = []
        for key in METHODS:
            places = [ranks[f"{mode}-s{i}", key] for i in range(n)]
            pairs.append([p <= slots for p in places])
            print(mode, key, sum(pairs[-1]), "/", n, "median rank", statistics.median(places))
        old, new = pairs
        counts = dict(default=sum(old), over_error=sum(new),
                      wins=sum(b and not a for a, b in zip(old, new)),
                      losses=sum(a and not b for a, b in zip(old, new)))
        check(counts == report["counts"][mode], mode)
    counts = report["counts"]
    passed = (counts["oracle-1"]["over_error"] == 1 and counts["noisy-0.1"]["over_error"] >= 16
              and counts["random-0"]["over_error"] <= 4)
    check(passed and report["count_gates"] is True, "count gates")
    print("122 table hashes matched. Ranking counts pass.", summary)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
