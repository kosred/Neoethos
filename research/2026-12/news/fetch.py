"""Forex Factory calendar until the end of 2024. Reads the file as a stream and
hangs up at the first row of 2025, so nothing later is kept.

curl -sSL https://huggingface.co/datasets/Ehsanrs2/Forex_Factory_Calendar/resolve/main/forex_factory_cache.csv | python3 -I fetch.py news.csv
"""
import csv
import io
import sys
from datetime import datetime, timezone

SEAL = datetime(2025, 1, 1, tzinfo=timezone.utc)
KEEP = ("Currency", "Impact", "Event", "Actual", "Forecast", "Previous")

csv.field_size_limit(10_000_000)
rows, last, back = 0, None, 0
with open(sys.argv[1], "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(("utc", *KEEP))
    for row in csv.DictReader(io.TextIOWrapper(sys.stdin.buffer, "utf-8", newline="")):
        when = datetime.fromisoformat(row["DateTime"]).astimezone(timezone.utc)
        if when >= SEAL:
            break
        back += last is not None and when < last
        last = when
        out.writerow((when.strftime("%Y-%m-%dT%H:%M:%S"), *(row[k] for k in KEEP)))
        rows += 1
print(f"{rows} rows until {last}, {back} out of order")
