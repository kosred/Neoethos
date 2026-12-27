"""Sensitivity checks for research/2026-12/flow/flow.py at 13c80ce7.

Python 3 + NumPy + pandas. Running this file uses synthetic data only.
No price loaders, brokers or network. No changes to the registered tests.

In a separate replay, pass grid's t, now, enter, leave and minute arrays
to quote_audit immediately after they are built. Save counts by pair and
horizon. Keep the decision mask separate from realized label availability.
For each pair and horizon call paired(d['day'][use], price[use], flow[use],
move[use]) on the common finite predictions returned by guesses. Supply
observed moves in pips. The first quarter seeds the prior scale.
Both columns are reported only on subsequent dates. Concatenate each column across pairs
and average by date before using the project's tstat. This remains conditional
on complete labels unless every missing execution has been resolved.
"""
import numpy as np
import pandas as pd


def quote_audit(t, now, enter, leave, minute):
    """Classify scheduled decisions before any outcome/feature filtering."""
    age = t - 1 - minute[now]
    eligible = (t - 61 >= minute[0]) & (now >= 0) & (age >= 0) & (age <= 3)
    status = np.select(
        [~eligible, enter < 0, leave < 0],
        ["no_history", "no_entry_quote", "exit_unknown"],
        default="both_quotes",
    )
    return eligible, status


def paired(day, price, flow, move):
    """Daily paired gross scores. The reference uses the original full scale.
    Lagged scales use only earlier quarters. Neither series is cash P&L.
    """
    day = pd.DatetimeIndex(day)
    a = np.column_stack((price, flow, move)).astype(float)
    if (len(a) != len(day) or day.hasnans or not day.is_monotonic_increasing
            or not np.isfinite(a).all() or a.shape[1] != 3):
        raise ValueError("need aligned, finite, chronological predictions and labels")
    q = day.to_period("Q")
    if q.nunique() < 2:
        raise ValueError("reserve one quarter for calibration")

    def scale(past):
        sd = past.std(axis=0)
        if not (np.isfinite(sd) & (sd > 0)).all():
            raise ValueError("undefined scale")
        return sd

    def gain(rows, sd):
        p, f, y = (rows / sd).T
        return (f - p) * y

    ref = gain(a, scale(a))
    lagged = np.full(len(a), np.nan)
    for k in q.unique()[1:]:
        lagged[q == k] = gain(a[q == k], scale(a[q < k]))
    rows = pd.DataFrame({"full": ref, "prior": lagged}, index=day)
    return rows.loc[q > q[0]].groupby(level=0).mean()


def synthetic():
    # 40 calibration days, then 40 identical predictions, then 40 flat moves.
    days = pd.DatetimeIndex(np.concatenate([
        pd.bdate_range(start, periods=40).values
        for start in ("2021-07-01", "2021-10-01", "2022-01-03")
    ]))
    x = np.tile([-1., 1.], 60)
    p = np.r_[x[:80], 2*x[80:]]
    y = np.r_[x[:80], np.zeros(40)]
    for size in (0.1, 4.0):
        f = np.r_[x[:80], size*x[80:]]
        d = paired(days, p, f, y)
        assert len(d) == 80 and (d.prior == 0).all()
        assert (d.full.iloc[:40] * (2 - size) > 0).all()
        assert (d.full.iloc[40:] == 0).all()
        assert paired(days[:80], p[:80], f[:80], y[:80]).prior.equals(d.prior.iloc[:40])
        # Reproduce the full-period score and the 4-lag Bartlett t in library.py.
        score = (f / f.std() - p / p.std()) * y / y.std()
        np.testing.assert_allclose(d.full, score[40:], atol=1e-12)
        e = score - score.mean()
        variance_sum = e @ e + 2 * sum((1 - j/5) * (e[j:] @ e[:-j]) for j in range(1, 5))
        t = score.sum() / np.sqrt(variance_sum)
        assert np.isclose(t, np.sign(2 - size) * 7.095748751869)
        print("full-period t", t)
        print("suffix scale", size, "first held-out day", d.iloc[0].to_dict())

    t = np.array([100, 115, 130])
    now = t - 1
    entry = t + 1
    exit_row = t + 16
    minutes = np.arange(200)
    before, initial = quote_audit(t, now, entry, exit_row, minutes)
    after, gaps = quote_audit(t, now, np.array([101, -1, 131]),
                              np.array([-1, 131, 146]), minutes)
    assert np.array_equal(before, after) and before.all()
    assert (initial == "both_quotes").all()
    assert gaps.tolist() == ["exit_unknown", "no_entry_quote", "both_quotes"]
    try:
        paired(days, p, np.ones(120), y)
    except ValueError:
        pass
    else:
        raise AssertionError("constant forecast should not produce a score")


if __name__ == "__main__":
    synthetic()
