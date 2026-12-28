"""PR 62 synthetic-only cross-check of d4565d07, no external inputs.
Run python feed_copies_check.py with our band_check.py beside it (NumPy, pandas).
The 60 noisy copies share one underlying path. No inference about real feeds.
"""
from collections import deque
from io import StringIO
from statistics import mean

import numpy as np
import pandas as pd

from band_check import invented, minutes


def make_days():
    data, calendar, digest = invented()
    assert digest == "f5c9a5764caf906a9f37a9487afdfcf6748c65fd0fb3ab1260839a7521af27c3"
    shape = (len(calendar), 450)
    op, cl = (np.empty(shape) for _ in range(2))
    for i, d in enumerate(calendar):
        r = data[d]
        t = minutes(r) - 570
        r, t = r[t >= 0], t[t >= 0]
        # Only the invented fixture gets missing quotes filled.
        nearest = np.maximum(0, t.searchsorted(np.arange(450), side="right") - 1)
        cl[i] = r[nearest, 4] / 4
        op[i] = cl[i]
        op[i, t] = r[:, 1] / 4
    return calendar, op, cl


def ledger(calendar, op, cl):
    hist = [deque(maxlen=14) for _ in range(12)]
    rows = []
    for i, (d, end) in enumerate(calendar.items()):
        held, cash = 0, 0.
        states = []
        enabled = i >= 14 and d != "2015-10-12"
        opening = op[i, 0]
        for j, t in enumerate(range(30, end-570, 30)):
            price = cl[i, t-1]
            if enabled and len(hist[j]) == 14:
                band = sum(hist[j])/14
                target = held
                if price > max(previous, opening)*(1+band):
                    target = 1
                elif price < min(previous, opening)*(1-band):
                    target = -1
                cash -= (target-held) * op[i, t+1]
                held = target
            states.append(held)
            hist[j].append(abs(price/opening-1))
        previous = cl[i, end-571]
        if enabled:
            rows.append((d[:4], states, (cash+held*op[i, end-570])/opening))
    return rows


def copies():
    calendar, op, cl = make_days()
    base = ledger(calendar, op, cl)
    rng = np.random.default_rng(3)
    all_days, matched, correlations = [], [], []
    for _ in range(60):
        factor = .992 * (1 + np.cumsum(rng.normal(0., 2e-6, len(calendar))))[:, None]
        # d4565d07 broadcasts one draw per minute over all four prices.
        # Consume the next missingness draws even when no quotes are dropped.
        noise = rng.normal(0., .4, op.shape)
        rng.random(op.shape)
        alt = ledger(calendar, np.rint(10*(op*factor + noise))/10,
                     np.rint(10*(cl*factor + noise))/10)
        pairs = list(zip(base, alt, strict=True))
        correlations.append(np.corrcoef([r[2] for r in base], [r[2] for r in alt])[0, 1])
        for year in ("2015", "2016"):
            pool = [(b-a, sa == sb) for (y, sa, a), (_, sb, b) in pairs if y == year]
            all_days.append(abs(mean(v for v, _ in pool))*25200)
            matched.append(abs(mean(v for v, same in pool if same))*25200)
    for name, vec in (("all", all_days), ("matched", matched), ("correlation", correlations)):
        print(name, len(vec), "min/median/p95/max", np.round(np.quantile(vec, [0,.5,.95,1]), 4),
              "above 1/3", sum(v > 1 for v in vec), sum(v > 3 for v in vec))
    assert len(base) == 504 and len(all_days) == 120
    assert sum(v > 1 for v in all_days) == 49 and sum(v > 3 for v in all_days) == 2
    assert len(matched) == 120 and max(matched) < .22
    assert round(min(correlations), 4) == .9808


def export_check():
    # A validity flag is not a direction. The third pair has unknown state.
    raw = {"future_side": [-1, 0, 1, 1], "cfd_side": [1, 0, 1, 1]}
    valid = {"future_side": [1, 1, 1, 1], "cfd_side": [1, 1, 0, 1]}

    def round_trip(suffix):
        table = pd.DataFrame(raw)
        for key, flags in valid.items():
            table[key+suffix] = flags
        return pd.read_csv(StringIO(table.to_csv(index=False)))

    mask = np.array(valid["cfd_side"], bool)
    for suffix in ("", "_ok"):
        table = round_trip(suffix)
        if suffix:
            recovered = table.future_side_ok.eq(1) & table.cfd_side_ok.eq(1)
            assert np.array_equal(recovered, mask)
        a, b = table.future_side[mask], table.cfd_side[mask]
        equal = a == b
        active = (a != 0) | (b != 0)
        print("suffix", repr(suffix), "equal", equal.sum(), len(a),
              "active equal", equal[active].sum(), active.sum())
        if suffix:
            assert table[list(raw)].to_dict("list") == raw
            assert equal.sum() == 2 and equal[active].sum() == 1 and active.sum() == 2
        else:
            assert equal.all() and active.all()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    export_check()
    copies()
