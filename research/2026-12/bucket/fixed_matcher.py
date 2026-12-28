"""Offline fixed EURUSD triples_dir10/all, Jan 2016. Standard library, Python 3.11+.

python3 fixed_matcher.py  # in this directory, inputs pinned to 21edc6c5
No search, fit, broker or order API. Book.decide uses the original closed-bar
(now, rise) features and zero-based columns.txt indices, at one scheduled hour.
The caller supplies as-of values in original units and validates bar timing.
Unavailable original values use NaN. Omitted columns are errors.

The audit can reconstruct decisions from recorded active rules. It cannot
certify underlying quotes, raw indicators, costs, fills or new data performance.
Signal first. The first-barrier label is used only in the separate audit.
"""
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
# Original strict prior-six-month P80, #62 issuecomment-8157970866.
P80 = 1.4278222067976847
HASH = {
    "fixed_2016_01_rules.csv": "feb3b3b497cc7ed7d1ac608bf280615e8b3c8d0ea9c8736079c8dc4982913b9a",
    "fixed_2016_01_hours.csv": "80733856722faa0e0c705a4fbca9cee214da34db57b5ba498da40d993eb0b2a3",
    "rules.csv": "5ec85f9f8c44a81893389c3fef2593be66dd5a2303bc6244eaddd4f37759f250",
    "hours.csv": "affd44e9a33ed11f72c68fc2142ec0af2fbca2527d0ebe61e8d9b9ce6b4ded29",
    "ledger.csv": "1c1328c4a7bdd6da1fda4611d21d37fc5ffb18565dfa567d5ab5fa26e7e755b9",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == HASH[name], "Unexpected file: " + name)
    return csv.DictReader(io.StringIO(data.decode("utf8")))


def identity(r):
    return tuple(int(r[k]) for k in ("side", "a", "b", "c"))


class Decision(NamedTuple):
    active: tuple
    vote: float
    side: int  # +1, -1, 0 (abstain). No price or outcome filter.


class Book(NamedTuple):
    rules: tuple
    weight: tuple
    limits: MappingProxyType

    @classmethod
    def january(cls):
        rules, weight, limits = [], [], {}
        for r in rows("fixed_2016_01_rules.csv"):
            require(int(r["rule"]) == len(rules), "Rule IDs out of order")
            rules.append(identity(r))
            weight.append(float(r["weight"]))
            for key, q in zip("abc", rules[-1][1:]):
                x = r["limit_" + key]
                require(bool(x) == (q % 6 < 2), "Missing or extraneous limit")
                value = float(x) if x else None
                require(limits.setdefault(q, value) == value, "Contradictory limits")
        require(len(rules) == 200 and all(map(math.isfinite, weight)), "Incomplete book")
        return cls(tuple(rules), tuple(weight), MappingProxyType(limits))

    def vote_for(self, active):
        """Only rule IDs reach this stage. No historical outcomes or vote updates."""
        ids = tuple(active)
        require(all(type(i) is int and 0 <= i < len(self.rules) for i in ids)
                and len(set(ids)) == len(ids), "Invalid active rule IDs")
        vote = math.fsum(self.rules[i][0] * self.weight[i] for i in ids)
        return Decision(ids, vote, int(vote > P80) - int(vote < -P80))

    def match(self, true_ids):
        """All three exact condition IDs must be true. Never rerank or deduplicate votes."""
        return self.vote_for(i for i, (_, a, b, c) in enumerate(self.rules)
                             if a in true_ids and b in true_ids and c in true_ids)

    def decide(self, columns):
        """columns[col] = (now, rise). Use supplied sign vs the prior native bar.
        For price-level outputs, now is last price minus the level in pip units.
        rise is measured on the original output before that conversion.
        """
        active = set()
        for q, limit in self.limits.items():
            col, k = divmod(q, 6)
            value, change = columns[col]
            if not math.isfinite(value):
                continue
            require(change in (-1, 0, 1), "Invalid rise code")
            if k == 0:
                yes = value >= limit
            elif k == 1:
                yes = value <= limit
            else:
                yes = (value > 0, value < 0, change > 0, change < 0)[k - 2]
            if yes:
                active.add(q)
        return self.match(active)


def calendar():
    london = ZoneInfo("Europe/London")
    d = datetime(2016, 1, 1)
    while d < datetime(2025, 1, 1):
        if d.weekday() < 5:
            for h in range(7, 20):
                yield d.replace(hour=h, tzinfo=london).astimezone(timezone.utc)
        d += timedelta(days=1)


def audit():
    book = Book.january()
    own = [r for r in rows("rules.csv") if r["month"] == "2016-01"]
    require(tuple(map(identity, own)) == book.rules, "Original rule list differs")
    high = {r["hour"]: r["utc"] for r in rows("hours.csv") if r["utc"].startswith("2016-01")}
    active = {utc: [] for utc in high.values()}
    for i, rule in enumerate(own):
        for hour in rule["hours"].split():
            active[high[hour]].append(i)
    labels = {}
    original = {}
    proven_times = set()
    for r in rows("ledger.csv"):
        key = (r["bucket"], r["way"])
        if key not in (("triples_dir10", "all"), ("pairs_dir10", "proven")):
            continue
        t = r["utc"]
        side = {"long": 1, "short": -1}[r["side"]]
        outcome = {"time": 0, "both in one minute": 2, "no price": 3,
                   "target": side, "stop": -side}[r["path_10_10"]]
        require(labels.setdefault(t, outcome) == outcome, "Conflicting old labels at " + t)
        if key == ("pairs_dir10", "proven"):
            proven_times.add(t)
        if key[0] == "triples_dir10" and t.startswith("2016-01"):
            original[t] = side
    require(set(original) == set(active), "Old January exports disagree")

    months, weeks = defaultdict(Counter), defaultdict(Counter)
    n = january = overlap = matched = proven_labels = 0
    worst = 0.0
    for at, row in zip(calendar(), rows("fixed_2016_01_hours.csv"), strict=True):
        t = at.strftime("%Y-%m-%dT%H:%M")
        require(t == row["utc"], "Schedule mismatch at " + t)
        n += 1
        ids = tuple(map(int, row["rules"].split()))
        out = book.vote_for(ids)
        # A necessary condition for AND rules. Every term in each active rule
        # must be true. Their union must not imply any listed-inactive rule.
        forced = {q for i in ids for q in book.rules[i][1:]}
        require(book.match(forced).active == ids, "Inconsistent activation set at " + t)
        printed = float(row["vote"])
        worst = max(worst, abs(printed - out.vote))
        require(math.isclose(printed, out.vote, rel_tol=5.1e-12, abs_tol=1e-13), "Vote at " + t)
        require(int(row["high"]) == int(out.side != 0), "Cutoff at " + t)
        if out.side:
            require(printed * out.side > 0, "Side at " + t)

        label = int(row["first"])
        require(label in (-1, 0, 1, 2, 3) and int(row["priced"]) == int(label != 3),
                "Malformed first barrier at " + t)
        if t in labels:
            overlap += 1
            proven_labels += int(t in proven_times)
            require(labels[t] == label, "Ledger mismatch at " + t)
        if t.startswith("2016-01"):
            january += 1
            require(out.side == original.get(t, 0), "January decision at " + t)
            if out.side:
                require(ids == tuple(active[t]), "January rule mask at " + t)
                matched += len(ids)
            continue

        m = months[t[:7]]
        m["scheduled"] += 1
        if not out.side:
            m["abstain"] += 1
        elif label in (-1, 1):
            category = "right" if out.side == label else "wrong"
            m[category] += 1
            weeks[at.date() - timedelta(days=at.weekday())][category] += 1
        else:
            m[{0: "timeout", 2: "ambiguous", 3: "unpriced"}[label]] += 1

    require(len(months) == 107 and january == 273, "Incomplete calendar")
    require(overlap == len(labels) and proven_labels == len(proven_times), "Ledger coverage")
    totals = sum(months.values(), Counter())
    good, bad = totals["right"], totals["wrong"]
    require(good + bad > 0, "No resolved calls")
    p = good / (good + bad)
    ss = math.fsum((w["right"] - p * (w["right"] + w["wrong"])) ** 2 for w in weeks.values())
    require(ss > 0, "Degenerate weekly statistic")
    t_stat = (good - bad) / (2 * math.sqrt(ss))
    balance = Counter("more_right" if m["right"] > m["wrong"] else
                      "more_wrong" if m["wrong"] > m["right"] else
                      "tie" if m["right"] else "no_clear" for m in months.values())
    print("Scheduled, max vote error, original label overlap:", n, worst, overlap)
    print("Old pairs/proven labels only (not frozen votes):", proven_labels)
    print("January hours, high decisions, matched activations:", january, len(original), matched)
    print("After January:", dict(totals))
    print("Direction, week t, month counts:", p, t_stat, dict(balance))
    return months


if __name__ == "__main__":
    audit()
