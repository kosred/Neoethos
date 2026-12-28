"""PR 62, bda1b5bf. Read only the two ranking exports, never prices.

python3 -I ranking_recount.py ORIGINAL EXACT > recount.json
0 = count thresholds met and matching outputs with changed label census,
1 = count gate failed, 2 = invalid/incomplete or inconsistent evidence,
3 = identical label censuses (a copied run cannot establish an intervention).
The census covers the selection frame. A change corroborates different runs
but cannot authenticate the exact transformation. Check run receipts separately.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

COUNTS = {"oracle-1": 1, "noisy-0.1": 20, "noisy-0.05": 20, "random-0": 20}
TAGS = [f"{c}-s{i}" for c, count in COUNTS.items() for i in range(count)]
METHODS = ("default", "over_error")
STATE = ("regime_", "smc_", "session_", "fp_")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate JSON key")
    return result


def entries(path, fields):
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    require(rows and all(len(r) == fields and re.fullmatch("[0-9a-f]{64}", r[-1])
                         for r in rows), f"invalid {path.name}")
    require(len({r[0] for r in rows}) == len(rows), f"duplicate in {path.name}")
    return rows


def recount(rows, names, target, k, excluded):
    """Reconstruct finite slots even if some state columns failed coverage."""
    n = len(names)
    ordered = sorted(rows, key=lambda x: x["index"])
    require([r["index"] for r in ordered] == list(range(n)), "column indices")
    require([r["name"] for r in ordered] == names, "column order or identity")
    for r in rows:
        require(all(type(r[key]) is bool for key in ("forced", "competitive", "kept", "purged"))
                and not r["purged"], "flags")
        if r["name"].startswith(STATE):
            require(r["forced"] and r["score"] is None, "invalid state row")
        if r["score"] is not None:
            require(type(r["score"]) in (int, float) and math.isfinite(r["score"])
                    and r["score"] >= 0 and r["rows"] >= 30, "invalid score or sample size")
    plant = ordered[target]
    require(not plant["forced"] and plant["timeframe_group"] == 0
            and plant["score"] is not None, "invalid plant")
    finite = sorted((r for r in rows if r["score"] is not None),
                    key=lambda r: (-r["score"], r["index"]))
    # The export maps both +infinity (ranked state) and NaN (excluded) to null.
    head = n - excluded - len(finite)
    states = sum(name.startswith(STATE) for name in names)
    require(0 <= excluded <= n and 0 <= head <= states and all(
        r["name"].startswith(STATE) and r["score"] is None and r["forced"] and r["kept"]
        for r in rows[:head]), "state slots")
    require(rows[head:head + len(finite)] == finite, "score order")
    slots = min(k + states - head, len(finite))
    winners = {r["index"] for r in finite[:slots]}
    for r in rows:
        require(r["competitive"] == (r["index"] in winners), "competitive flag")
        require(not r["competitive"] or r["kept"], "winner removed")
    require(plant["kept"] == (target in winners), "base plant rescued")
    fixed = [(r["index"], r["score"], r["rows"], r["forced"], r["timeframe_group"])
             for r in ordered if r["index"] != target]
    summary = dict(score=plant["score"], rank=finite.index(plant) + 1,
                   cutoff=[finite[slots-1]["score"], finite[slots-1]["index"]],
                   rows=plant["rows"], scored=len(finite), slots=slots,
                   selected=target in winners, kept=plant["kept"],
                   daily=sum(names[i].startswith("D1_") for i in winners),
                   table_sha256=digest(rows))
    return summary, digest(fixed), winners


def inspect(folder):
    columns = entries(folder / "stage1-columns.txt", 2)
    names = [name for name, _ in columns]
    planted = entries(folder / "planted.txt", 3)
    require([r[0] for r in planted] == TAGS, "control roster")
    name = planted[0][1]
    target = names.index(name)
    require(all(r[1] == name for r in planted), "plant changed")
    require(columns[target][1] == planted[0][2], "oracle digest")
    require(len({r[2] for r in planted if r[0].startswith("random-")}) == 20,
            "repeated noise digest")
    controls, baseline = {}, None
    for tag, _, fingerprint in planted:
        data = json.loads((folder / f"{tag}-prefilter-ranking.json").read_bytes(),
                          object_pairs_hook=unique)
        census = data["label_census_default"]
        require(census["label_fell_back_to_forward_return"] is False, "label fallback")
        require(data["columns_considered"] == census["columns_considered"] == len(names),
                "column count")
        k, horizon = data["top_k"], data["label_horizon_bars"]
        require(0 < k < len(names) and horizon > 0, "budget or horizon")
        record = {"planted_sha256": fingerprint}
        fixed, winners, support = [], [], []
        for method in METHODS:
            table = data["ranking_" + method]
            if method == "default":
                require(sum(r["kept"] for r in table) == census["columns_kept"], "kept count")
            info, stable, ids = recount(table, names, target, k, census["columns_unrankable"])
            fixed.append(stable)
            support.append({r["index"]: (r["rows"], r["score"] is None, r["forced"],
                                          r["timeframe_group"]) for r in table})
            winners.append(ids)
            record[method] = info
        require(support[0] == support[1], "different score support")
        for key in ("rows", "slots", "scored"):
            require(record["default"][key] == record["over_error"][key], key)
        record["common"] = len(winners[0] & winners[1])
        controls[tag] = record
        # Quotas and template additions can change the final vocabulary size.
        stable_census = {key: v for key, v in census.items() if key != "columns_kept"}
        invariant = (k, horizon, stable_census, fixed, record["default"]["rows"])
        if baseline is None:
            baseline = invariant
        require(invariant == baseline, f"{tag}: background, support or settings changed")
    labels = {key: census[key] for key in ("label_up", "label_down", "label_vertical",
              "label_ambiguous", "label_undefined", "label_short_win",
              "label_short_loss", "label_vertical_short")}
    return dict(column=name, index=target, stage1_sha256=digest(columns),
                top_k=k, horizon=horizon, controls=controls), labels


def audit(original, mirror):
    require(not original.samefile(mirror), "same directory")
    a, left = inspect(original)
    b, right = inspect(mirror)
    require(digest(a) == digest(b), "paired exports disagree")
    counts = {}
    for control, n in COUNTS.items():
        pairs = [tuple(a["controls"][f"{control}-s{i}"][m]["selected"] for m in METHODS)
                 for i in range(n)]
        counts[control] = dict(default=sum(x for x, _ in pairs), over_error=sum(y for _, y in pairs),
                               wins=pairs.count((False, True)), losses=pairs.count((True, False)))
    passed = (counts["oracle-1"]["over_error"] == 1
              and counts["noisy-0.1"]["over_error"] >= 16
              and counts["random-0"]["over_error"] <= 4)
    a.update(original_sha256=digest(a), mirror_sha256=digest(b),
             counts=counts, count_gates=passed, original_labels=left, mirror_labels=right,
             census_changed=left != right, paired_outputs_equal=True,
             exact_intervention="requires separate run receipts")
    return a, 3 if left == right else int(not passed)


if __name__ == "__main__":
    try:
        if len(sys.argv) != 3:
            raise ValueError("expected ORIGINAL EXACT")
        report, status = audit(Path(sys.argv[1]), Path(sys.argv[2]))
        print(json.dumps(report, indent=2, allow_nan=False))
        sys.exit(status)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        print(f"Invalid ranking evidence: {error}", file=sys.stderr)
        sys.exit(2)
