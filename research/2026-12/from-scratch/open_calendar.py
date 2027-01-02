"""Days on which banks pay, markets are open and months end. Needs `pip install holidays`."""
import datetime as dt

import holidays
import pandas as pd


def settlement_days(first, last):
    """The 5th, 10th, ... of the month, moved back to the last day on which Japanese banks are open."""
    japan, days = holidays.country_holidays("JP", years=range(first, last + 2)), set()
    closed = lambda d: d.weekday() > 4 or d in japan or (d.month, d.day) in {(1, 1), (1, 2), (1, 3), (12, 31)}
    for d in pd.date_range(f"{first}-01-01", f"{last}-12-31"):
        if d.day % 5 == 0:
            d = d.date()
            while closed(d):
                d -= dt.timedelta(1)
            days.add(d)
    return days


def open_days(first, last):
    """Weekdays on which the banks of London and the stock exchange of New York are both open."""
    span = range(first, last + 1)
    closed = set(holidays.country_holidays("GB", subdiv="ENG", years=span)) | set(holidays.financial_holidays("NYSE", years=span))
    days = pd.bdate_range(f"{first}-01-01", f"{last}-12-31")
    return days[[d.date() not in closed for d in days]]


def month_ends(days):
    return pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max())
