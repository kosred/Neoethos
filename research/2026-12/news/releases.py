"""Turns news.csv (fetch.py) into releases with their real minute.

Two faults of the file are repaired, with rules that never look at a price:
1. The file kept Iranian summer time after Iran dropped it, the site did not. From 22 March to
   21 September of 2023 and 2024 the stamps are one hour early.
2. Of several releases in the same minute the site prints the time once. The rest carry midnight in
   Tehran. They get, in this order: the usual local time of the same release within a year, or the
   time of the release that shares at least 80% of its days, counted both ways.
"""
import numpy as np
import pandas as pd

HOME = {
    "USD": "America/New_York", "CAD": "America/Toronto", "EUR": "Europe/Berlin", "GBP": "Europe/London",
    "CHF": "Europe/Zurich", "AUD": "Australia/Sydney", "NZD": "Pacific/Auckland", "JPY": "Asia/Tokyo",
}
UNITS = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12, "%": 1.0}
YEAR = 366  # days on each side that define "usual"
# The partner rule picks business inventories for these two; the Census Bureau prints them at 08:30.
FIXED = {("USD", "Retail Sales m/m"): 510, ("USD", "Core Retail Sales m/m"): 510}


def number(text):
    text = str(text).replace(",", "").strip()
    unit = UNITS.get(text[-1:])
    try:
        return float(text[:-1]) * unit if unit else float(text)
    except ValueError:
        return np.nan


def read(path):
    d = pd.read_csv(path, dtype=str)
    d = d[d.Currency.isin(HOME)].reset_index(drop=True)
    stamp = pd.to_datetime(d.utc).dt.tz_localize("UTC")
    shown = stamp.dt.tz_convert("Asia/Tehran").dt.tz_localize(None)
    season = shown.dt.month * 100 + shown.dt.day
    late = pd.to_timedelta(np.where(shown.dt.year.isin([2023, 2024]) & season.between(321, 921), 60, 0), unit="min")
    shown = (shown + late).dt.round("min")  # what the site displayed
    d["date"] = shown.dt.normalize()
    d["when"] = (stamp + late).dt.round("min").where(shown != d.date)
    return d


def usual_time(days, clock, day):
    """Minute of the day at home that a release has on at least 80% of its timed dates near `day`."""
    near = clock[(np.abs(days - day) <= YEAR) & ~np.isnan(clock)]
    if len(near) < 3:
        return None
    values, counts = np.unique(near, return_counts=True)
    return values[counts.argmax()] if counts.max() >= 0.8 * len(near) else None


def together(first, second, day):
    """How often two releases share their day around `day`: 1 when always, both ways."""
    first, second = (set(x[np.abs(x - day) <= YEAR]) for x in (first, second))
    return len(first & second) / len(first | second) if len(first) >= 4 else 0.0


def at_home(day, minute, zone):
    """The instant of a local time whose day in Tehran is `day`."""
    for shift in (0, -1, 1):
        there = (pd.Timestamp(day + shift, unit="D") + pd.Timedelta(minutes=minute)).tz_localize(zone, ambiguous=True, nonexistent="shift_forward")
        if there.tz_convert("Asia/Tehran").tz_localize(None).normalize() == pd.Timestamp(day, unit="D"):
            return there.tz_convert("UTC")


def releases(path):
    d = read(path)
    d["how"] = np.where(d.when.notna(), "given", "")
    kept = []
    for currency, g in d.groupby("Currency"):
        g = g.copy()
        local = g.when.dt.tz_convert(HOME[currency])
        clock = (local.dt.hour * 60 + local.dt.minute).to_numpy(float)
        days = g.date.to_numpy().astype("datetime64[D]").astype(int)
        event, how = g.Event.to_numpy(), g.how.to_numpy(object)
        rows_of = {e: np.flatnonzero(event == e) for e in np.unique(event)}
        found = clock.copy()
        for rows in rows_of.values():
            for i in rows[np.isnan(clock[rows])]:
                minute = FIXED.get((currency, event[i]), usual_time(days[rows], clock[rows], days[i]))
                if minute is not None:
                    found[i], how[i] = minute, "usual"
        known = {}  # day -> {release: its minute, given or usual}
        for i in np.flatnonzero(~np.isnan(found)):
            known.setdefault(days[i], {})[event[i]] = found[i]
        for i in np.flatnonzero(np.isnan(found)):
            share = {x: together(days[rows_of[event[i]]], days[rows_of[x]], days[i]) for x in known.get(days[i], ())}
            family = lambda x: x.split()[0] == event[i].split()[0]  # German with German, French with French
            best = max(share, key=lambda x: (round(share[x], 1), family(x)), default=None)
            if best is not None and share[best] >= 0.8:
                found[i], how[i] = known[days[i]][best], "partner"
        whens = g.when.tolist()
        for i in np.flatnonzero(np.isnan(clock) & ~np.isnan(found)):
            whens[i] = at_home(int(days[i]), int(found[i]), HOME[currency])
        g["when"], g["how"] = pd.to_datetime(pd.Series(whens, index=g.index), utc=True), how
        kept.append(g[(g.how != "") & g.when.notna()])
    out = pd.concat(kept)
    for name in ("Actual", "Forecast"):
        out[name.lower()] = out[name].map(number)
    out = out[out.when < pd.Timestamp("2025-01-01", tz="UTC")]
    return out.sort_values(["when", "Currency", "Event"], kind="stable")[["when", "how", "Currency", "Impact", "Event", "actual", "forecast"]].reset_index(drop=True)
