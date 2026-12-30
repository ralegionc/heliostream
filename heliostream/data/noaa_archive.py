"""Archived real-time solar wind: what the live feed looked like in the past.

NOAA's live JSON (noaa_live.py) only covers the last few days. To test the
model on the live feed over a long past window we need an archive of the same
real-time-quality data. Two public sources, no account or key needed:

* DSCOVR, the main spacecraft: NOAA NCEI keeps the operational one-minute
  products SWPC makes from the real-time stream (`m1m` magnetometer, `f1m`
  Faraday cup). These are not the reprocessed "science" files.
  Listing: https://archive.data.noaa.gov/satellite-spaceweather (S3 API)
* ACE, the backup: SWPC's daily real-time lists (`*_ace_mag_1m.txt`,
  `*_ace_swepam_1m.txt`), mirrored at sohoftp.nascom.nasa.gov.

`build_feed` stitches them together the way the SWPC feed switches: a day comes
from DSCOVR when DSCOVR has usable data that day and from ACE otherwise. Only
fill values are removed. Spikes, gaps and quality-flagged minutes stay in,
because they are in the live feed too.

The tables come out in the live JSON's column layout (time_tag, bt, by_gsm,
bz_gsm / time_tag, density, speed), so noaa_live.clean_window can read them.
"""
from __future__ import annotations

import gzip
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C

ARCHIVE = "https://archive.data.noaa.gov/satellite-spaceweather"
DSCOVR_PREFIX = {"mag": "DSCOVR/DSCOVR/MAG/m1m", "plasma": "DSCOVR/DSCOVR/FC/f1m"}
ACE_DAILY = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily"
ACE_FILE = {"mag": "{d}_ace_mag_1m.txt", "plasma": "{d}_ace_swepam_1m.txt"}

MAG_COLS = ["bt", "by_gsm", "bz_gsm"]
PLASMA_COLS = ["density", "speed"]
CACHE = C.DATA_DIR / "live"

# A DSCOVR day with less than this share of usable minutes counts as an outage
# and the day is taken from ACE instead.
MIN_DAY_COVERAGE = 0.5


# --------------------------------------------------------------------------
# Readers (pure functions on bytes / text, so they can be tested offline)
def read_dscovr_nc(raw: bytes, kind: str) -> pd.DataFrame:
    """Read one DSCOVR m1m/f1m daily netCDF3 file (gzipped or not)."""
    from scipy.io import netcdf_file

    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    nc = netcdf_file(io.BytesIO(raw), mmap=False)
    try:
        t = pd.to_datetime(np.asarray(nc.variables["time"].data, dtype="float64"),
                           unit="ms")
        names = {"mag": {"bt": "bt", "by_gsm": "by_gsm", "bz_gsm": "bz_gsm"},
                 "plasma": {"density": "proton_density", "speed": "proton_speed"}}[kind]
        out = pd.DataFrame({"time_tag": t})
        for col, var in names.items():
            v = nc.variables[var]
            vals = np.asarray(v.data, dtype="float64").copy()
            for key in ("missing_value", "_FillValue"):
                fill = v._attributes.get(key)
                if fill is not None:
                    vals[np.isclose(vals, float(fill))] = np.nan
            vals[vals <= -9999] = np.nan
            out[col] = vals
    finally:
        nc.close()
    return out


def read_ace_txt(text: str, kind: str) -> pd.DataFrame:
    """Read one SWPC daily ACE real-time list (mag or swepam, 1-minute)."""
    rows = [ln.split() for ln in text.splitlines()
            if ln and ln[0].isdigit() and len(ln.split()) >= 7]
    if not rows:
        return pd.DataFrame(columns=["time_tag"] + (MAG_COLS if kind == "mag"
                                                    else PLASMA_COLS))
    a = pd.DataFrame(rows)
    t = pd.to_datetime(a[0] + a[1].str.zfill(2) + a[2].str.zfill(2) + a[3].str.zfill(4),
                       format="%Y%m%d%H%M")
    num = a.iloc[:, 6:].apply(pd.to_numeric, errors="coerce")
    if kind == "mag":   # S Bx By Bz Bt Lat Lon
        out = pd.DataFrame({"time_tag": t, "bt": num[10], "by_gsm": num[8],
                            "bz_gsm": num[9]})
        miss = -999.0
    else:               # S Density Speed Temperature
        out = pd.DataFrame({"time_tag": t, "density": num[7], "speed": num[8]})
        miss = -9999.0
    cols = [c for c in out.columns if c != "time_tag"]
    out[cols] = out[cols].mask(out[cols] <= miss)
    return out


# --------------------------------------------------------------------------
# Download with an on-disk cache under artifacts/data/live (gitignored)
def _get(url, timeout=120, **params):
    import requests
    r = requests.get(url, params=params or None, timeout=timeout)
    r.raise_for_status()
    return r


def list_dscovr_month(kind: str, year: int, month: int) -> dict:
    """Map 'YYYYMMDD' -> S3 key for one month. If a day was published more than
    once, keep the earliest version: it is the one closest to real time."""
    prefix = f"{DSCOVR_PREFIX[kind]}/{year}/{month:02d}/"
    keys, token = [], None
    while True:
        params = {"list-type": 2, "prefix": prefix}
        if token:
            params["continuation-token"] = token
        xml = _get(ARCHIVE, **params).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    by_day = {}
    for k in sorted(keys, key=lambda k: re.search(r"_p(\d+)", k).group(1)):
        day = re.search(r"_s(\d{8})", k).group(1)
        by_day.setdefault(day, k)
    return by_day


def _cached(path: Path, url: str) -> bytes | None:
    if path.exists():
        return path.read_bytes()
    try:
        data = _get(url).content
    except Exception:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)          # never leave a half-written file in the cache
    return data


def dscovr_day(kind, day, key, cache=CACHE):
    raw = _cached(cache / "dscovr" / kind / Path(key).name, f"{ARCHIVE}/{key}")
    return None if raw is None else read_dscovr_nc(raw, kind)


def ace_day(kind, day, cache=CACHE):
    name = ACE_FILE[kind].format(d=day)
    raw = _cached(cache / "ace" / kind / name, f"{ACE_DAILY}/{name}")
    if raw is None or not raw[:1].isascii() or b"<html" in raw[:200].lower():
        return None
    return read_ace_txt(raw.decode("ascii", "replace"), kind)


def _coverage(df, cols):
    if df is None or df.empty:
        return 0.0
    return float(df[cols].notna().all(axis=1).sum()) / 1440.0


def build_feed(start: str, stop: str, cache=CACHE, verbose=True):
    """Stitch the archived real-time feed for [start, stop).

    Returns (mag, plasma, sources): two 1-minute tables in the live JSON's
    layout, and a Series giving the spacecraft ('DSCOVR', 'ACE' or 'none')
    used for each day.
    """
    days = pd.date_range(start, stop, freq="D", inclusive="left")
    listing = {}
    for y, m in sorted({(d.year, d.month) for d in days}):
        for kind in ("mag", "plasma"):
            listing.setdefault(kind, {}).update(list_dscovr_month(kind, y, m))

    # fetch and read the DSCOVR days in parallel; downloads are network-bound
    from concurrent.futures import ThreadPoolExecutor
    wanted = {d.strftime("%Y%m%d") for d in days}
    jobs = [(kind, ds, key) for kind in ("mag", "plasma")
            for ds, key in listing[kind].items() if ds in wanted]
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = dict(zip([(k, ds) for k, ds, _ in jobs],
                       pool.map(lambda j: dscovr_day(j[0], j[1], j[2], cache), jobs)))

    mags, plas, src = [], [], {}
    for i, d in enumerate(days):
        ds = d.strftime("%Y%m%d")
        dm, dp = got.get(("mag", ds)), got.get(("plasma", ds))
        if min(_coverage(dm, MAG_COLS), _coverage(dp, PLASMA_COLS)) >= MIN_DAY_COVERAGE:
            src[d] = "DSCOVR"
        else:
            am, ap = ace_day("mag", ds, cache), ace_day("plasma", ds, cache)
            if am is not None and ap is not None:
                dm, dp, src[d] = am, ap, "ACE"
            else:
                src[d] = "DSCOVR" if dm is not None or dp is not None else "none"
        if dm is not None:
            mags.append(dm)
        if dp is not None:
            plas.append(dp)
        if verbose and (i % 60 == 0 or i == len(days) - 1):
            print(f"  feed {ds}  ({i + 1}/{len(days)} days)")

    def _cat(frames, cols):
        if not frames:
            return pd.DataFrame(columns=["time_tag"] + cols)
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates("time_tag", keep="last").sort_values("time_tag")
        return df.reset_index(drop=True)

    return (_cat(mags, MAG_COLS), _cat(plas, PLASMA_COLS),
            pd.Series(src, name="source"))
