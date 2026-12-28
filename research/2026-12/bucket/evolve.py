"""EURUSD bucket proposal operators only. No prices, execution or fitness here.

Map every eligible VectorTA indicator ID to all its exported bucket condition
IDs (6 * column + operator). One allele per indicator, including timeframe and
parameter alternatives. A genome is a sorted tuple of distinct condition IDs.
The caller supplies the complete expected manifest, never a ranked shortlist.
Use a single fixed manifest and seed per run. Log every proposal, even repeats.
"""
from itertools import combinations, product
from random import Random
from math import isfinite


class Pool:
    def __init__(self, expected, groups, seed):
        expected = tuple(expected)
        if not expected or len(set(expected)) != len(expected) or set(groups) != set(expected):
            raise ValueError("incomplete or duplicated indicator manifest")
        self.ids = tuple(sorted(expected))
        self.alleles = {}
        self.owner = {}
        columns = {}
        if type(seed) is not int:
            raise ValueError("explicit integer seed required")
        for key in self.ids:
            values = tuple(sorted(groups[key]))
            if not values:
                raise ValueError("indicator without a condition")
            for c in values:
                if type(c) is not int or c < 0 or c in self.owner:
                    raise ValueError("invalid or duplicate condition ID")
                if columns.setdefault(c // 6, key) != key:
                    raise ValueError("column assigned to two indicators")
                self.owner[c] = key
            self.alleles[key] = values
        self.limit = min(15, len(self.ids))
        self.rng = Random(seed)
        self.cursor = 0

    def check(self, g):
        if not isinstance(g, tuple) or not 1 <= len(g) <= self.limit:
            raise ValueError("invalid length or representation")
        if any(type(c) is not int or c not in self.owner for c in g):
            raise ValueError("unmapped condition")
        if tuple(sorted(g)) != g or len({self.owner[c] for c in g}) != len(g):
            raise ValueError("unordered or repeated indicator")
        return g

    def counts(self):
        # Coefficients through degree 15 of product(1 + choices_i * x).
        d = [1] + [0] * self.limit
        for key in self.ids:
            for i in range(self.limit, 0, -1):
                d[i] += len(self.alleles[key]) * d[i-1]
        return tuple(d[1:])

    def exhaustive(self, k):
        if not 1 <= k <= self.limit:
            raise ValueError("invalid length")
        for group in combinations(self.ids, k):
            for g in product(*(self.alleles[key] for key in group)):
                yield tuple(sorted(g))

    def family(self, key):
        return self.rng.choice(self.alleles[key])

    def immigrant(self):
        # Force every indicator into a proposal on a rotating basis, even
        # after a low individual score. Each size has positive probability.
        anchor = self.ids[self.cursor % len(self.ids)]
        self.cursor += 1
        keys = self.rng.sample([x for x in self.ids if x != anchor],
                               self.rng.randrange(self.limit))
        return tuple(sorted(self.family(x) for x in [anchor] + keys))

    def edit(self, g, op):
        self.check(g)
        used = {self.owner[c] for c in g}
        free = [x for x in self.ids if x not in used]
        if op == "add" and len(g) < self.limit:
            return tuple(sorted(g + (self.family(self.rng.choice(free)),)))
        if op == "drop" and len(g) > 1:
            i = self.rng.randrange(len(g))
            return g[:i] + g[i+1:]
        if op == "swap" and free:
            i = self.rng.randrange(len(g))
            c = self.family(self.rng.choice(free))
            return tuple(sorted(g[:i] + g[i+1:] + (c,)))
        if op == "variant":
            options = [c for c in g if len(self.alleles[self.owner[c]]) > 1]
            if options:
                old = self.rng.choice(options)
                new = self.rng.choice([x for x in self.alleles[self.owner[old]] if x != old])
                return tuple(sorted((set(g) - {old}) | {new}))
        raise ValueError("unavailable edit")

    def cross(self, a, b):
        union = {}
        for c in self.check(a) + self.check(b):
            union.setdefault(self.owner[c], set()).add(c)
        k = self.rng.randint(min(len(a), len(b)), min(len(union), self.limit))
        keys = self.rng.sample(sorted(union), k)
        return tuple(sorted(self.rng.choice(sorted(union[x])) for x in keys))

    def propose(self, scored, n):
        """Generate n (operator, parents, child) records. Higher score wins.
        Supply only fitness from closed, previously available training rows.
        No validation or test outcome may select its own parents.
        """
        if not scored or n < 3:
            raise ValueError("need parents and room for exploration")
        for g, score in scored.items():
            self.check(g)
            if not isfinite(score):
                raise ValueError("nonfinite fitness")
        ranked = sorted(scored, key=lambda g: (-scored[g], g))
        def pick():
            return min(self.rng.sample(ranked, min(2, len(ranked))),
                       key=lambda g: -scored[g])
        elite = ranked[0]
        out = [("keep", (elite,), elite)]
        # Explicit exploration quota, independent of recent wins or losses.
        for _ in range(max(1, n // 5)):
            out.append(("fresh", (), self.immigrant()))
        while len(out) < n:
            a = pick()
            ops = ["cross"]
            if len(a) < self.limit:
                ops.append("add")
            if len(a) > 1:
                ops.append("drop")
            if len(a) < len(self.ids):
                ops.append("swap")
            if any(len(self.alleles[self.owner[c]]) > 1 for c in a):
                ops.append("variant")
            op = self.rng.choice(ops)
            if op == "cross":
                b = pick()
                out.append((op, (a, b), self.cross(a,b)))
            else:
                out.append((op, (a,), self.edit(a,op)))
        return out


def closed_before(records, start_us, decision_us):
    """Eligibility only. Each record is (decision_us, label_available_us, ...).
    Use the last availability time of EVERY required outcome. None stays pending.
    Call on an already isolated EURUSD stream. No file or network access.
    """
    if not 1325376000000000 <= start_us < decision_us < 1735689600000000:
        raise ValueError("outside isolated 2012-2024 calendar")
    for row in records:
        when, available = row[:2]
        if not 1325376000000000 <= when < 1735689600000000:
            raise ValueError("outside isolated 2012-2024 calendar")
        if available is not None and not when <= available < 1735689600000000:
            raise ValueError("invalid availability timestamp")
        if start_us <= when < decision_us and available is not None and available < decision_us:
            yield row
