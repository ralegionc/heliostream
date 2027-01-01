"""Offline tests for the archived live feed and the as-if-live replay."""
import gzip
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pytest

from heliostream import config as C, replay as R
from heliostream.data import noaa_archive as A, noaa_live


def minute_feed(start="2024-01-01", hours=72, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=hours * 60, freq="min")
    n = len(t)
    bz = rng.normal(0, 3, n)
    mag = pd.DataFrame({"time_tag": t, "bt": np.abs(bz) + 3, "by_gsm": rng.normal(0, 3, n),
                        "bz_gsm": bz})
    pla = pd.DataFrame({"time_tag": t, "density": rng.uniform(2, 10, n),
                        "speed": rng.uniform(350, 600, n)})
    return mag, pla


def drop_hours(df, start, hours):
    t0 = pd.Timestamp(start)
    m = (df.time_tag >= t0) & (df.time_tag < t0 + pd.Timedelta(hours=hours))
    out = df.copy()
    out.loc[m, out.columns[1:]] = np.nan
    return out


# --- the live service's gap handling -------------------------------------
def test_clean_window_fills_short_gaps():
    mag, pla = minute_feed(hours=24)
    w = noaa_live.clean_window(drop_hours(mag, "2024-01-01 10:00", 2), pla)
    assert len(w) == C.LOOKBACK
    assert list(w.columns) == C.RAW_COLS
    assert w.notna().all().all()


def test_clean_window_rejects_long_gap():
    mag, pla = minute_feed(hours=24)
    with pytest.raises(RuntimeError):
        noaa_live.clean_window(mag, drop_hours(pla, "2024-01-01 08:00", 6))


def test_parse_table_keeps_only_the_active_spacecraft():
    rows = [
        {"time_tag": "2026-12-30T18:00:00", "active": True, "source": "SOLAR1",
         "proton_density": 2.0, "proton_speed": 600.0},
        {"time_tag": "2026-12-30T18:00:00", "active": False, "source": "ACE",
         "proton_density": 0.3, "proton_speed": 610.0},
    ]
    df = noaa_live.parse_table(rows)
    assert len(df) == 1 and df.source.iloc[0] == "SOLAR1"
    assert df.density.iloc[0] == 2.0 and df.speed.iloc[0] == 600.0
    old = noaa_live.parse_table([["time_tag", "dst"], ["2026-12-30 18:00:00", "-35"]])
    assert list(old.columns) == ["time_tag", "dst"]


# --- archive readers -------------------------------------------------------
ACE_MAG = """:Data_list: 20250815_ace_mag_1m.txt
# Missing data values: -999.9
#------------------------------------------------------------------------------------
2025 08 15  0000   60902       0    0    -0.6    -1.1    -5.0     5.1   -76.0   243.5
2025 08 15  0001   60902      60    9  -999.9  -999.9  -999.9  -999.9  -999.9  -999.9
2025 08 15  0002   60902     120    0    -1.4    -1.3    -4.8     5.2   -68.7   223.8
"""
ACE_SWEPAM = """# Missing data values: Density and Speed = -9999.9, Temp. = -1.00e+05
#-------------------------------------------------------------------------
2025 08 15  0000   60902       0    0        0.6      471.5     6.04e+04
2025 08 15  0001   60902      60    9    -9999.9    -9999.9    -1.00e+05
"""


def test_read_ace_txt():
    m = A.read_ace_txt(ACE_MAG, "mag")
    assert list(m.columns) == ["time_tag", "bt", "by_gsm", "bz_gsm"]
    assert m.time_tag.iloc[2] == pd.Timestamp("2025-08-15 00:02")
    assert m.bz_gsm.iloc[0] == -5.0 and m.bt.iloc[0] == 5.1 and m.by_gsm.iloc[0] == -1.1
    assert m.iloc[1, 1:].isna().all()
    p = A.read_ace_txt(ACE_SWEPAM, "plasma")
    assert p.density.iloc[0] == 0.6 and p.speed.iloc[0] == 471.5
    assert p.iloc[1, 1:].isna().all()


def _write_nc(path, kind):
    from scipy.io import netcdf_file
    t0 = pd.Timestamp("2024-05-11").value // 10**6
    with netcdf_file(path, "w") as nc:
        nc.createDimension("time", 3)
        tv = nc.createVariable("time", "f8", ("time",))
        tv[:] = [t0, t0 + 60_000, t0 + 120_000]
        tv.units = "milliseconds since 1970-01-01T00:00:00Z"
        names = (["bt", "by_gsm", "bz_gsm"] if kind == "mag"
                 else ["proton_density", "proton_speed"])
        for i, nm in enumerate(names):
            v = nc.createVariable(nm, "f4", ("time",))
            v[:] = [1.0 + i, -99999.0, 3.0 + i]
            v.missing_value = -99999.0


@pytest.mark.parametrize("kind", ["mag", "plasma"])
def test_read_dscovr_nc(tmp_path, kind):
    p = tmp_path / "x.nc"
    _write_nc(p, kind)
    raw = gzip.compress(p.read_bytes())
    df = A.read_dscovr_nc(raw, kind)
    assert len(df) == 3
    assert df.time_tag.iloc[1] == pd.Timestamp("2024-05-11 00:01")
    cols = A.MAG_COLS if kind == "mag" else A.PLASMA_COLS
    assert list(df.columns) == ["time_tag"] + cols
    assert df[cols].iloc[1].isna().all()
    assert df[cols[0]].iloc[0] == 1.0


def test_build_feed_switches_to_ace_when_dscovr_is_out(monkeypatch):
    mag, pla = minute_feed(start="2025-08-01", hours=48)
    day = lambda df, d: df[df.time_tag.dt.strftime("%Y%m%d") == d].reset_index(drop=True)
    monkeypatch.setattr(A, "list_dscovr_month",
                        lambda kind, y, m: {"20250801": "k1"})   # DSCOVR has day 1 only
    monkeypatch.setattr(A, "dscovr_day",
                        lambda kind, d, key, cache=None: day(mag if kind == "mag" else pla, d))
    def ace(kind, d, cache=None):                                   # ACE marked by bt = 99
        return day(mag, d).assign(bt=99.0) if kind == "mag" else day(pla, d)

    monkeypatch.setattr(A, "ace_day", ace)
    m, p, src = A.build_feed("2025-08-01", "2025-08-03", verbose=False)
    assert src.tolist() == ["DSCOVR", "ACE"]
    assert len(m) == len(p) == 48 * 60
    assert (m.loc[m.time_tag >= "2025-08-02", "bt"] == 99).all()
    assert (m.loc[m.time_tag < "2025-08-02", "bt"] != 99).all()


# --- the replay -------------------------------------------------------------
def test_replay_uses_only_past_data():
    mag, pla = minute_feed(hours=72)
    t = pd.Timestamp("2024-01-02 12:00")
    w1 = R.replay_windows(mag, pla, [t])[t]
    assert w1.index[-1] == t and len(w1) == C.LOOKBACK
    later = mag.time_tag >= t + pd.Timedelta(hours=1)
    mag2 = mag.copy()
    mag2.loc[later, "bz_gsm"] = -500.0                  # wreck the future
    w2 = R.replay_windows(mag2, pla, [t])[t]
    pd.testing.assert_frame_equal(w1, w2)


def test_replay_skips_hours_the_service_could_not_serve():
    mag, pla = minute_feed(hours=72)
    mag = drop_hours(mag, "2024-01-02 06:00", 8)
    ts = pd.date_range("2024-01-02 03:00", "2024-01-03 20:00", freq="h")
    got = R.replay_windows(mag, pla, ts)
    assert pd.Timestamp("2024-01-02 03:00") in got        # before the gap
    assert pd.Timestamp("2024-01-02 15:00") not in got    # gap inside the last 24 h
    assert pd.Timestamp("2024-01-03 20:00") in got        # gap has scrolled out


def test_targets_line_up_with_horizons():
    dst = pd.Series(np.arange(100.0), index=pd.date_range("2024-01-01", periods=100, freq="h"))
    y = R.targets(dst, dst.index[[10, 20]])
    assert y[0].tolist() == [10.0 + h for h in C.HORIZONS]
    assert np.isnan(R.targets(dst, dst.index[[99]])).all()


def test_rolling_factors_are_causal_and_calibrated():
    rng = np.random.default_rng(1)
    t = pd.date_range("2024-01-01", periods=24 * 200, freq="h")
    H = len(C.HORIZONS)
    mean = np.zeros((len(t), H)); std = np.ones((len(t), H))
    y = rng.normal(0, 2.0, (len(t), H))                # model is 2x overconfident
    f = R.rolling_factors(t, mean, std, y, window_days=30, min_n=200)
    assert np.isnan(f[:24 * 5]).all()                   # warm-up
    y2 = y.copy(); y2[24 * 100:] = 1e6                  # change the future only
    f2 = R.rolling_factors(t, mean, std, y2, window_days=30, min_n=200)
    np.testing.assert_array_equal(f[:24 * 100], f2[:24 * 100])
    have = np.isfinite(f).all(axis=1)
    cov = R.covered(mean[have], std[have], y[have], f[have]).mean()
    assert 0.87 <= cov <= 0.93
    assert R.covered(mean, std, y, np.full(H, 1.645)).mean() < 0.65


def test_fetch_window_flags_a_guessed_dst(monkeypatch):
    mag, pla = minute_feed(hours=24)
    monkeypatch.setattr(noaa_live, "_table", lambda url: mag if url == noaa_live.MAG else pla)
    monkeypatch.setattr(noaa_live, "fetch_recent_dst", lambda: None)
    w, d0 = noaa_live.fetch_window()
    assert d0 == noaa_live.FALLBACK_DST and w.attrs.get("dst0_fallback")
    monkeypatch.setattr(noaa_live, "fetch_recent_dst", lambda: -120.0)
    w, d0 = noaa_live.fetch_window()
    assert d0 == -120.0 and not w.attrs.get("dst0_fallback")
