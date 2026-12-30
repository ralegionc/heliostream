"""Replay an archived live feed through the model as if it were happening now.

For every forecast hour t we pretend the live service is called at the top of
the next hour. It sees only the last 24 hours of one-minute data before that
moment (the size of NOAA's `*-1-day.json` feed), cleans it with the service's
own gap handling (noaa_live.clean_window) and forecasts Dst at t+1 ... t+6.
If the service would have failed (too many gaps), there is no forecast for
that hour, just as there would have been none on the live dashboard.

Nothing after the call time is ever used to build the inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import evaluate as E
from .data import noaa_live
from .serve import window_inputs

FEED_HOURS = 24


def replay_windows(mag, pla, origins, lookback=C.LOOKBACK, feed_hours=FEED_HOURS):
    """Return {t: hourly window} for each origin hour t the service could serve.

    mag / pla: 1-minute tables in the live JSON layout with a datetime
    `time_tag` column, sorted by time.
    """
    mt = pd.to_datetime(mag["time_tag"]).values
    pt = pd.to_datetime(pla["time_tag"]).values
    span = np.timedelta64(feed_hours, "h")
    out = {}
    for t in pd.DatetimeIndex(origins):
        call = np.datetime64(t + pd.Timedelta(hours=1))   # top of the next hour
        ma, mb = np.searchsorted(mt, call - span), np.searchsorted(mt, call)
        pa, pb = np.searchsorted(pt, call - span), np.searchsorted(pt, call)
        if mb - ma == 0 or pb - pa == 0:
            continue
        try:
            w = noaa_live.clean_window(mag.iloc[ma:mb], pla.iloc[pa:pb], lookback)
        except RuntimeError:
            continue
        out[t] = w
    return out


def forecast(model, norm, windows: dict, dst0: pd.Series):
    """Batch-forecast replayed windows. Returns (times, mean, std) with
    mean/std of shape (N, H). Origins without a known dst0 are skipped."""
    times, xs, sws, d0 = [], [], [], []
    for t, w in windows.items():
        d = dst0.get(t, np.nan)
        if not np.isfinite(d):
            continue
        x, swf, _ = window_inputs(norm, w)
        if not (np.isfinite(x).all() and np.isfinite(swf).all()):
            continue
        times.append(t); xs.append(x); sws.append(swf); d0.append(d)
    if not times:
        H = len(C.HORIZONS)
        return pd.DatetimeIndex([]), np.zeros((0, H)), np.zeros((0, H))
    model.eval()
    with torch.no_grad():
        mean, logvar = model(torch.from_numpy(np.stack(xs)),
                             torch.from_numpy(np.asarray(d0, np.float32)),
                             torch.from_numpy(np.stack(sws)))
    return pd.DatetimeIndex(times), mean.numpy(), np.exp(0.5 * logvar.numpy())


def targets(dst: pd.Series, times):
    """Observed Dst at t+h for each origin t and horizon h -> (N, H)."""
    times = pd.DatetimeIndex(times)
    return np.stack([dst.reindex(times + pd.Timedelta(hours=h)).values
                     for h in C.HORIZONS], axis=1).astype("float64")


def rolling_factors(times, mean, std, y, window_days=90, alpha=0.1, min_n=500):
    """Split-conformal factors recomputed each day from recent live forecasts.

    For a forecast made at t, only forecasts whose targets were already
    observed by t (made at or before t - 6 h) and no older than `window_days`
    are used. Returns (N, H) factors, NaN where there was too little history.
    """
    times = pd.DatetimeIndex(times)
    out = np.full(mean.shape, np.nan)
    lag = pd.Timedelta(hours=C.MAX_HORIZON)
    win = pd.Timedelta(days=window_days)
    tv = times.values
    for day in pd.DatetimeIndex(times.normalize().unique()):
        lo = np.searchsorted(tv, np.datetime64(day - win))
        hi = np.searchsorted(tv, np.datetime64(day - lag), side="right")
        if hi - lo < min_n:
            continue
        f = E.conformal_factors(mean[lo:hi], std[lo:hi], y[lo:hi], alpha=alpha)
        rows = times.normalize() == day
        out[rows] = f
    return out


def covered(mean, std, y, factors):
    """Boolean (N, H): was the observed value inside mean +/- factor * std?"""
    return (y >= mean - factors * std) & (y <= mean + factors * std)
