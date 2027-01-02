"""Download monthly Binance archives up to 2024-12 and store compact daily arrays.

python3 fetch.py <cache-dir>    needs about 200 MB. Nothing from 2025 on is requested.
"""
import concurrent.futures as cf, csv, hashlib, io, json, re, sys, time, urllib.error, urllib.parse, urllib.request, zipfile
from pathlib import Path

LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
LAST_MONTH = "2024-12"
NOT_COINS = {"USDCUSDT", "BUSDUSDT", "DEFIUSDT", "BTCDOMUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT"}


def get(url):
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.parse.quote(url, safe=":/?=&"), timeout=60).read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise
        except OSError:
            pass
        time.sleep(1.5**attempt)
    raise RuntimeError(f"no answer from {url}")


def listing(prefix, tag, delimiter=False):
    found, marker = [], ""
    while True:
        query = f"{LIST}?prefix={prefix}&marker={marker}" + ("&delimiter=/" if delimiter else "")
        page = get(query).decode()
        found += re.findall(tag, page)
        if "<IsTruncated>true" not in page:
            return found
        following = re.search(r"<NextMarker>([^<]+)", page)
        marker = following.group(1) if following else re.findall(r"<Key>([^<]+)", page)[-1]


def rows(key):
    blob = get(FILES + key)
    listed = get(FILES + key + ".CHECKSUM").decode().split()[0]
    if hashlib.sha256(blob).hexdigest() != listed:
        raise RuntimeError(f"checksum of {key}")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        text = archive.read(archive.namelist()[0]).decode()
    return [row for row in csv.reader(io.StringIO(text)) if row and row[0].isdigit()]


def symbol(kind, name):
    prefix = {
        "perp": f"data/futures/um/monthly/klines/{name}/1d/",
        "spot": f"data/spot/monthly/klines/{name}/1d/",
        "funding": f"data/futures/um/monthly/fundingRate/{name}/",
        "mark": f"data/futures/um/monthly/markPriceKlines/{name}/1d/",
    }[kind]
    keys = [k for k in listing(prefix, r"<Key>([^<]+\.zip)</Key>") if k[-11:-4] <= LAST_MONTH]
    out = []
    for key in sorted(keys):
        for row in rows(key):
            if kind == "funding":
                out.append([int(row[0]), float(row[2])])
            else:  # open time, open, high, low, close, quote volume
                out.append([int(row[0]), *map(float, row[1:5]), float(row[7])])
    return out


def main():
    cache = Path(sys.argv[1])
    perps = [
        p.split("/")[-2]
        for p in listing("data/futures/um/monthly/klines/", r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", True)
    ]
    perps = [p for p in perps if p.endswith("USDT") and p not in NOT_COINS]
    jobs = [(kind, name) for name in perps for kind in ("perp", "funding", "spot")]
    jobs += [("mark", "BTCUSDT"), ("mark", "ETHUSDT")]  # carry_account.py
    failures = []

    def work(job):
        kind, name = job
        target = cache / kind / f"{name}.json"
        if not target.exists():
            data = symbol(kind, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data))

    with cf.ThreadPoolExecutor(24) as pool:
        for job, future in [(job, pool.submit(work, job)) for job in jobs]:
            if future.exception():
                failures.append((job, repr(future.exception())))
    print(len(jobs), "files wanted,", len(failures), "failed", failures[:5])


if __name__ == "__main__":
    main()
