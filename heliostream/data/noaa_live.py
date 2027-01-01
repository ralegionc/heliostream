"""Live upstream solar wind from NOAA SWPC.

Pulls the rolling real-time (RTSW) magnetometer and plasma JSON feeds. These
carry every L1 spacecraft SWPC receives (SOLAR-1, ACE, IMAP, DSCOVR); we keep
the rows SWPC has marked 'active', which is the spacecraft its own forecasters
use. Resamples to hourly and returns the most recent LOOKBACK-hour window
ready for the model.

SWPC retired the older /products/solar-wind/*-1-day.json files in 2026; they
now return 404, so this module reads /json/rtsw/ instead. Also makes a best-effort fetch
of a real-time Dst anchor for the physics initial condition.

Requires internet; the build sandbox cannot reach NOAA, so this path is
exercised on a networked machine (or via `serve --demo`, which uses the
synthetic simulator instead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C

BASE = "https://services.swpc.noaa.gov/json/rtsw"
MAG = f"{BASE}/rtsw_mag_1m.json"
PLASMA = f"{BASE}/rtsw_wind_1m.json"
FALLBACK_DST = -15.0   # nT, used only when no real-time Dst can be fetched
# RTSW column names -> the names the rest of this module uses
RENAME = {"proton_density": "density", "proton_speed": "speed"}
# Candidate real-time Dst-like products (tried in order; optional).
DST_CANDIDATES = [
    "https://services.swpc.noaa.gov/products/kyoto-dst.json",
]


def parse_table(rows):
    """JSON rows -> DataFrame. Accepts SWPC's two layouts: a list of records
    (RTSW, where only rows marked active are kept) or a header row followed
    by value rows (the older products)."""
    if rows and isinstance(rows[0], dict):
        df = pd.DataFrame(rows)
        if "active" in df:
            df = df[df["active"].astype(bool)]
        return df.rename(columns=RENAME).reset_index(drop=True)
    header, data = rows[0], rows[1:]
    return pd.DataFrame(data, columns=header)


def _table(url, timeout=30):
    import requests
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return parse_table(r.json())


def _to_hourly(df, time_col, num_cols):
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True).dt.tz_localize(None)
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index(time_col).sort_index()
    return df[num_cols].resample("h").mean()


def fetch_recent_dst():
    """Best-effort real-time Dst [nT]; None if unavailable."""
    import requests
    for url in DST_CANDIDATES:
        try:
            tbl = _table(url)
            val_col = [c for c in tbl.columns if c.lower() not in
                       ("time_tag", "time")][-1]
            return float(pd.to_numeric(tbl[val_col], errors="coerce").dropna().iloc[-1])
        except Exception:
            continue
    return None


def clean_window(mag, pla, lookback=C.LOOKBACK):
    """Turn raw 1-minute mag + plasma tables into the model's hourly window.

    This is the live service's gap handling, kept in one place so the archive
    replay (heliostream/replay.py) runs exactly the same code: hourly means,
    gaps of up to 3 hours filled by interpolation, longer gaps dropped, and an
    error if fewer than `lookback` clean hours remain.
    """
    mag_h = _to_hourly(mag, "time_tag", ["by_gsm", "bz_gsm", "bt"])
    pla_h = _to_hourly(pla, "time_tag", ["density", "speed"])
    df = mag_h.join(pla_h, how="inner").rename(columns={
        "bz_gsm": "bz", "by_gsm": "by", "density": "n", "speed": "v"})
    df = df[["bt", "bz", "by", "v", "n"]].interpolate(limit=3).dropna()

    if len(df) < lookback:
        raise RuntimeError(f"Only {len(df)} clean hours from NOAA; "
                           f"need {lookback}. Try again shortly.")
    return df.iloc[-lookback:].copy()


def fetch_window(lookback=C.LOOKBACK):
    """Return (window_df, dst0). window_df has RAW_COLS at hourly cadence,
    length >= lookback (most recent hours). dst0 is the physics init state."""
    mag = _table(MAG)          # time_tag, bt, by_gsm, bz_gsm, ... (active spacecraft)
    pla = _table(PLASMA)       # time_tag, density, speed, ...
    window = clean_window(mag, pla, lookback)

    dst0 = fetch_recent_dst()
    if dst0 is None:
        # Fall back to a quiet-time anchor so the dashboard still shows
        # something, but say so: the current Dst is the model's starting point
        # and most of its skill, so during a storm this guess is badly wrong.
        dst0 = FALLBACK_DST
        window.attrs["dst0_fallback"] = True
    return window, float(dst0)
