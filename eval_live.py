"""Score the model on the messy live feed, next to the same hours on clean data.

Window: 2024-01-01 to 2025-12-31, after the training data ends (2014-2023).
It holds the two biggest storms in twenty years (May and October 2024) and
DSCOVR's outage in August to September 2025, when the feed switched to ACE.

Two runs over the same forecast hours, same model, same targets:
  clean  NASA OMNI hourly data, tidied after the fact (what the model was tested on)
  live   NOAA's archived real-time feed, replayed hour by hour as if live

Needs internet the first time (no account or key). Downloads are cached in
artifacts/data/live/ (gitignored). Usage:  python eval_live.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from heliostream import config as C, evaluate as E, replay as R, train as T
from heliostream.data import features as F, noaa_archive as A, omni

START, STOP = "2024-01-01", "2026-01-01"
CACHE = A.CACHE
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parent / "docs" / "live_replay_results.json"


def cached(name, make):
    p = CACHE / name
    if p.exists():
        return pd.read_parquet(p)
    df = make()
    df.to_parquet(p)
    return df


print("1/4  clean OMNI hourly data")
clean = cached("omni_2024_2025.parquet",
               lambda: omni.fetch("2023-12-30", "2026-01-02", use_hapiclient=False))
# OMNI stamps each hour at its middle (00:30 for 00:00-01:00); the live hourly
# bins are stamped at the start, so line them up.
clean.index = clean.index.floor("h")
clean = clean.asfreq("h")
dst = clean["dst"]

print("2/4  archived real-time feed (DSCOVR, ACE during outages)")
if not (CACHE / "feed_sources.parquet").exists():
    m_, p_, s_ = A.build_feed("2023-12-31", STOP)
    m_.to_parquet(CACHE / "feed_mag.parquet")
    p_.to_parquet(CACHE / "feed_plasma.parquet")
    s_.to_frame().to_parquet(CACHE / "feed_sources.parquet")
mag = pd.read_parquet(CACHE / "feed_mag.parquet")
pla = pd.read_parquet(CACHE / "feed_plasma.parquet")
src = pd.read_parquet(CACHE / "feed_sources.parquet")["source"]
src.index = pd.to_datetime(src.index)

model, norm, _ = T.load("hybrid")
saved = np.array(json.loads((C.MODEL_DIR / "calibration.json").read_text())["factors_per_h"])
origins = pd.date_range(START, STOP, freq="h", inclusive="left")

print("3/4  replaying the live feed hour by hour")
windows = R.replay_windows(mag, pla, origins)
t_live, m_live, s_live = R.forecast(model, norm, windows, dst)

# clean run: the usual windowing on OMNI, on the same origin hours
X, _, d0, swf, idx = F.make_windows(F.engineer(clean), norm)
ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(d0) & np.isfinite(swf).all(axis=1)
t_all = clean.index[idx]
ok &= (t_all >= START) & (t_all < STOP)
with torch.no_grad():
    mc, lv = model(torch.from_numpy(X[ok]), torch.from_numpy(d0[ok]), torch.from_numpy(swf[ok]))
t_clean, m_clean, s_clean = t_all[ok], mc.numpy(), np.exp(0.5 * lv.numpy())

# common hours where both runs forecast and all six targets are observed
y_all = R.targets(dst, origins)
has_y = np.isfinite(y_all).all(axis=1)
common = origins[has_y].intersection(t_live).intersection(t_clean)
pick = lambda t, a: a[pd.Index(t).get_indexer(common)]
y = R.targets(dst, common)
runs = {"clean": (pick(t_clean, m_clean), pick(t_clean, s_clean)),
        "live": (pick(t_live, m_live), pick(t_live, s_live))}
persist = np.repeat(dst.reindex(common).values[:, None], len(C.HORIZONS), axis=1)

print("4/4  scoring\n")
storm = y < C.STORM_THRESHOLD
intense = y < C.INTENSE_THRESHOLD
rmse = lambda p, m=None: float(np.sqrt(np.mean(((p - y) ** 2)[m] if m is not None else (p - y) ** 2)))


def score(mean, std):
    cov_saved = R.covered(mean, std, y, saved)
    return {
        "rmse_all": rmse(mean), "rmse_storm": rmse(mean, storm),
        "rmse_intense": rmse(mean, intense),
        "rmse_per_h": [float(np.sqrt(np.mean((mean[:, j] - y[:, j]) ** 2)))
                       for j in range(y.shape[1])],
        "rmse_storm_per_h": [float(np.sqrt(np.mean((mean[storm[:, j], j] - y[storm[:, j], j]) ** 2)))
                             for j in range(y.shape[1])],
        "coverage_saved": float(cov_saved.mean()),
        "coverage_saved_per_h": cov_saved.mean(axis=0).tolist(),
        "coverage_saved_storm": float(cov_saved[storm].mean()),
    }


res = {k: score(*v) for k, v in runs.items()}
res["persistence"] = {"rmse_all": rmse(persist), "rmse_storm": rmse(persist, storm),
                      "rmse_intense": rmse(persist, intense),
                      "rmse_per_h": [float(np.sqrt(np.mean((persist[:, j] - y[:, j]) ** 2)))
                                     for j in range(y.shape[1])]}

# recalibration on recent live data (rolling 90 days, updated daily)
recal = {}
for k, (mean, std) in runs.items():
    f = R.rolling_factors(common, mean, std, y, window_days=90)
    have = np.isfinite(f).all(axis=1)
    cs = R.covered(mean[have], std[have], y[have], saved)
    cr = R.covered(mean[have], std[have], y[have], f[have])
    st = storm[have]
    recal[k] = {"hours": int(have.sum()), "coverage_saved": float(cs.mean()),
                "coverage_rolling": float(cr.mean()),
                "coverage_saved_storm": float(cs[st].mean()),
                "coverage_rolling_storm": float(cr[st].mean()),
                "width_saved": float(np.mean(2 * saved * std[have])),
                "width_rolling": float(np.mean(2 * f[have] * std[have]))}

# which spacecraft fed each forecast
day_src = src.reindex(common.normalize()).values
by_src = {}
for s in ("DSCOVR", "ACE"):
    m = day_src == s
    if m.sum():
        by_src[s] = {"hours": int(m.sum()),
                     "rmse_live": float(np.sqrt(np.mean((runs["live"][0][m] - y[m]) ** 2))),
                     "rmse_clean": float(np.sqrt(np.mean((runs["clean"][0][m] - y[m]) ** 2)))}

# Diagnostic: the live feed is measured at L1, about an hour upstream; OMNI is
# shifted to Earth's bow shock. Holding the live data back one hour shows how
# much of any live advantage is just that extra hour of lead.
lag = {t: windows[t - pd.Timedelta(hours=1)] for t in common
       if t - pd.Timedelta(hours=1) in windows}
t_lag, m_lag, _ = R.forecast(model, norm, lag, dst)
lag_common = pd.Index(common).isin(t_lag)
m_lag = m_lag[pd.Index(t_lag).get_indexer(common[lag_common])]
yl, sl = y[lag_common], storm[lag_common]
diag_lag = {"hours": int(lag_common.sum()),
            "rmse_all": float(np.sqrt(np.mean((m_lag - yl) ** 2))),
            "rmse_storm": float(np.sqrt(np.mean((m_lag[sl] - yl[sl]) ** 2))),
            "clean_rmse_all": float(np.sqrt(np.mean((runs["clean"][0][lag_common] - yl) ** 2))),
            "clean_rmse_storm": float(np.sqrt(np.mean((runs["clean"][0][lag_common][sl] - yl[sl]) ** 2)))}

# How often the live service had nothing to show, overall and in storms
storm_origin = pd.Series(y_all[:, 0] < C.STORM_THRESHOLD, index=origins) & pd.Series(has_y, index=origins)
served = pd.Series(origins.isin(t_live), index=origins)
clean_served = pd.Series(origins.isin(t_clean), index=origins)
availability = {"live_all": float(served[has_y].mean()), "clean_all": float(clean_served[has_y].mean()),
                "live_storm": float(served[storm_origin].mean()),
                "clean_storm": float(clean_served[storm_origin].mean())}

# Is live minus clean more than luck? Resample whole days (block bootstrap).
rng = np.random.default_rng(0)
day = common.normalize()
days_u, day_id = np.unique(day, return_inverse=True)
se = {k: (v[0] - y) ** 2 for k, v in runs.items()}


def boot(mask):
    diffs = []
    for _ in range(2000):
        pickd = rng.integers(0, len(days_u), len(days_u))
        w = np.bincount(pickd, minlength=len(days_u))[day_id][:, None] * mask
        if w.sum() == 0:
            continue
        diffs.append(np.sqrt((se["live"] * w).sum() / w.sum()) -
                     np.sqrt((se["clean"] * w).sum() / w.sum()))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


bootstrap = {"live_minus_clean_all_95ci": boot(np.ones_like(y)),
             "live_minus_clean_storm_95ci": boot(storm.astype(float))}

# storms in the window (Dst below -100 at some point, separated by quiet time)
d = dst.loc[START:STOP]
below = d < C.STORM_THRESHOLD
seg = (below != below.shift()).cumsum()[below]
storms = []
for _, g in d[below].groupby(seg):
    if g.min() < C.INTENSE_THRESHOLD:
        tp = g.idxmin()
        near = (common >= tp - pd.Timedelta(hours=24)) & (common <= tp + pd.Timedelta(hours=24))
        win24 = (origins >= tp - pd.Timedelta(hours=24)) & (origins <= tp + pd.Timedelta(hours=24))
        row = {"peak_time": str(tp), "min_dst": float(g.min()),
               "live_served": float(served[win24].mean())}
        for k in ("clean", "live"):
            row[f"rmse_{k}"] = (float(np.sqrt(np.mean((runs[k][0][near] - y[near]) ** 2)))
                                if near.any() else None)
        storms.append(row)

out = {
    "window": [START, STOP],
    "origin_hours": len(origins),
    "live_served_hours": len(t_live),
    "clean_served_hours": int(ok.sum()),
    "common_hours": len(common),
    "storm_hours_h1": int(storm[:, 0].sum()),
    "intense_hours_h1": int(intense[:, 0].sum()),
    "storms_below_minus100": storms,
    "days_by_source": src.loc[START:].value_counts().to_dict(),
    "saved_conformal_factors": saved.tolist(),
    "availability": availability, "bootstrap": bootstrap, "live_held_back_1h": diag_lag,
    "results": res, "recalibration": recal, "by_source": by_src,
}
OUT.write_text(json.dumps(out, indent=2))

# ---- print -----------------------------------------------------------------
print(f"forecast hours: {len(origins)}; live service could serve {len(t_live)} "
      f"({len(t_live) / len(origins):.1%}); clean {ok.sum()}; scored on {len(common)} common hours")
print(f"storms below -100 nT: {len(storms)}; worst {min(s['min_dst'] for s in storms):.0f} nT\n")
print(f"{'RMSE (nT)':<14}{'all':>8}{'storm':>8}{'intense':>9}   " +
      "".join(f"{'+%dh' % h:>7}" for h in C.HORIZONS))
for k in ("clean", "live", "persistence"):
    r = res[k]
    print(f"{k:<14}{r['rmse_all']:>8.2f}{r['rmse_storm']:>8.2f}{r['rmse_intense']:>9.2f}   " +
          "".join(f"{v:>7.2f}" for v in r["rmse_per_h"]))
print(f"\n{'storm RMSE':<14}" + "".join(f"{'+%dh' % h:>7}" for h in C.HORIZONS))
for k in ("clean", "live"):
    print(f"{k:<14}" + "".join(f"{v:>7.2f}" for v in res[k]["rmse_storm_per_h"]))
print("\n90% intervals, saved calibration (fitted on 2020-2022 clean data):")
for k in ("clean", "live"):
    r = res[k]
    print(f"  {k:<6} coverage {r['coverage_saved']:.3f}  storm hours {r['coverage_saved_storm']:.3f}  "
          f"per h " + " ".join(f"{v:.3f}" for v in r["coverage_saved_per_h"]))
print("\nrecalibrated on the last 90 days of the same feed (after a 90-day warm-up):")
for k, r in recal.items():
    print(f"  {k:<6} saved {r['coverage_saved']:.3f} -> rolling {r['coverage_rolling']:.3f}   "
          f"storm {r['coverage_saved_storm']:.3f} -> {r['coverage_rolling_storm']:.3f}   "
          f"width {r['width_saved']:.1f} -> {r['width_rolling']:.1f} nT")
print("\nby spacecraft feeding the live run:")
for s, r in by_src.items():
    print(f"  {s:<7} {r['hours']:>6} h   live {r['rmse_live']:.2f}   clean {r['rmse_clean']:.2f}")
print(f"\nhours with a forecast: live {availability['live_all']:.1%} (storm hours "
      f"{availability['live_storm']:.1%}), clean {availability['clean_all']:.1%} "
      f"(storm hours {availability['clean_storm']:.1%})")
b = bootstrap
print(f"live minus clean RMSE, 95% interval (day blocks): all {b['live_minus_clean_all_95ci'][0]:+.2f} "
      f"to {b['live_minus_clean_all_95ci'][1]:+.2f}, storm {b['live_minus_clean_storm_95ci'][0]:+.2f} "
      f"to {b['live_minus_clean_storm_95ci'][1]:+.2f}")
d_ = diag_lag
print(f"live data held back 1 h: RMSE {d_['rmse_all']:.2f} storm {d_['rmse_storm']:.2f} "
      f"(clean on same hours {d_['clean_rmse_all']:.2f} / {d_['clean_rmse_storm']:.2f})")
print("\nworst storms (RMSE over all horizons, 24 h either side of the peak):")
for st in sorted(storms, key=lambda r: r["min_dst"])[:6]:
    f = lambda v: f"{v:6.1f}" if v is not None else "   n/a"
    print(f"  {st['peak_time'][:13]}  {st['min_dst']:6.0f} nT   clean {f(st['rmse_clean'])}   "
          f"live {f(st['rmse_live'])}   live served {st['live_served']:.0%}")
print(f"\nwrote {OUT}")
