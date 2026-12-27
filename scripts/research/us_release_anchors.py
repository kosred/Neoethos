"""Print first-release anchors for auditing a physically isolated US calendar.

Sources: dated US BLS news releases (opening summary and CPI Table A)
and US Department of Labor weekly reports (page 1, seasonally adjusted).
Times are published embargo expiries, not observed vendor arrival times.
These are selected examples around clock changes, not a sample for fitting
or a complete calendar. No forecasts, surprises, private inputs or network.
Never substitute later revisions. Match by series and reference period.
"""
import csv
import sys
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
BLS = "https://www.bls.gov/news.release/archives/"
DOL = "https://www.dol.gov/sites/dolgov/files/OPA/newsreleases/ui-claims/"
# Date, UTC hour (minute 30), release ID, two simultaneous first prints.
# Seasonally adjusted monthly payroll change in thousands and U-3 percent.
JOBS = (
    ("2014-07-03", 12, "14-1243", 288, 6.1),
    ("2014-11-07", 13, "14-2037", 214, 5.8),
    ("2014-12-05", 13, "14-2184", 321, 5.8),
    ("2015-07-02", 12, "15-1274", 223, 5.3),
    ("2023-03-10", 13, "23-0436", 311, 3.6),
    ("2023-04-07", 12, "23-0630", 236, 3.5),
    ("2023-11-03", 12, "23-2318", 150, 3.9),
    ("2023-12-08", 13, "23-2530", 199, 3.7),
    ("2024-03-08", 13, "24-0451", 275, 3.9),
    ("2024-04-05", 12, "24-0629", 303, 3.8),
    ("2024-11-01", 12, "24-2233", 12, 4.1),
    ("2024-12-06", 13, "24-2477", 227, 4.2),
)
# CPI-U headline and excluding food and energy, monthly percent SA,
# followed by headline and core twelve-month percent NSA.
CPI = (
    ("2023-03-14", 12, "23-0484", 0.4, 0.5, 6.0, 5.5),
    ("2023-11-14", 13, "23-2421", 0.0, 0.2, 3.2, 4.0),
    ("2024-03-12", 12, "24-0483", 0.4, 0.4, 3.2, 3.8),
    ("2024-11-13", 13, "24-2303", 0.2, 0.3, 2.6, 3.3),
)
# DOL document number, advance initial claims, insured unemployment.
# The two counts refer to different weeks ending on Saturdays.
CLAIMS = (
    ("2023-03-09", 13, "20230463", 211000, 1718000),
    ("2023-03-16", 12, "20230523", 192000, 1684000),
    ("2024-03-07", 13, "20240471", 217000, 1906000),
    ("2024-03-14", 12, "20240527", 209000, 1811000),
    ("2024-10-31", 12, "20242251", 216000, 1862000),
    ("2024-11-07", 13, "20242295", 221000, 1892000),
)
FIELDS = ("utc", "series", "reference_period", "value", "unit", "document", "source")


def anchors():
    for category, data, names in (
        ("empsit", JOBS, ("payroll_change_sa", "unemployment_rate_sa")),
        ("cpi", CPI, ("cpi_u_mom_sa", "core_cpi_u_mom_sa", "cpi_u_yoy_nsa", "core_cpi_u_yoy_nsa")),
        ("claims", CLAIMS, ("initial_claims_sa", "insured_unemployment_sa")),
    ):
        for stamp, hour, doc, *values in data:
            day = date.fromisoformat(stamp)
            utc = datetime.combine(day, time(8, 30), NY).astimezone(timezone.utc)
            if utc != datetime.combine(day, time(hour, 30), timezone.utc) or utc.year > 2024:
                raise ValueError(stamp)
            period = (day.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
            if category == "claims":
                url = DOL + doc + ".pdf"
            else:
                url = BLS + category + day.strftime("_%m%d%Y.htm")
                doc = "USDL-" + doc
            for i, (name, value) in enumerate(zip(names, values, strict=True)):
                unit = "thousand_jobs" if name == "payroll_change_sa" else "percent"
                if category == "claims":
                    saturday = day - timedelta(days=5 + 7*i)
                    assert saturday.weekday() == 5
                    period, unit = saturday.isoformat(), "count"
                yield (utc.strftime("%Y-%m-%dT%H:%M:%SZ"), name, period, value, unit, doc, url)


def discrepancies(normalized):
    """Compare normalized tuples (series, reference_period, UTC ISO Z, value, unit).

    Input is in memory. Filter externally to the permitted dates and canonical
    units. Extra series/periods outside these anchors are not evaluated.
    """
    lookup = {}
    for series, period, stamp, value, unit in normalized:
        lookup.setdefault((series, period), []).append((stamp, Decimal(str(value)), unit))
    for stamp, series, period, value, unit, _, url in anchors():
        expected = (stamp, Decimal(str(value)), unit)
        actual = lookup.get((series, period), [])
        if actual != [expected]:
            yield series, period, expected, actual, url


def check():
    rows = list(anchors())
    assert len(rows) == 52 and len({r[0] for r in rows}) == 22
    sample = [(s, p, t, v, u) for t, s, p, v, u, *_ in rows]
    assert not list(discrepancies(sample))
    for wrong_time, wrong_value in (("2024-03-07T12:30:00Z", 217000),
                                    ("2024-03-07T13:30:00Z", 210000)):
        altered = [(s, p, wrong_time, wrong_value, u)
                   if (s, p) == ("initial_claims_sa", "2024-03-02") else (s, p, t, v, u)
                   for s, p, t, v, u in sample]
        assert len(list(discrepancies(altered))) == 1
    assert len(list(discrepancies(sample[1:] + [sample[1]]))) == 2


if __name__ == "__main__":
    check()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(sorted(anchors()))
