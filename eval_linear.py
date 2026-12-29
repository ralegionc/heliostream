"""Linear regression baselines: no physics, no neural network.

Fitted on the same training hours and scored on the same test hours as the
other models. Run it with and without the current Dst to see how much that one
input is worth.

Usage: set HELIO_DUCKDB to the warehouse file, then  python eval_linear.py
"""
import os

import numpy as np

from heliostream import config as C
from heliostream.data import features as F
from heliostream.pipeline import load_dataset

db = os.environ.get("HELIO_DUCKDB")
if not db:
    raise SystemExit("Set HELIO_DUCKDB first.")

train, _, test = F.time_split(F.engineer(load_dataset("warehouse", duckdb_path=db)))
norm = F.fit_normalizer(train)


def windows(df):
    X, y, dst0, _, _ = F.make_windows(df, norm)
    X = X.reshape(len(X), -1).astype(np.float64)
    return X, y.astype(np.float64), dst0[:, None].astype(np.float64)


def fit_predict(A, y, B, ridge=1.0):
    A = np.hstack([A, np.ones((len(A), 1))])
    B = np.hstack([B, np.ones((len(B), 1))])
    w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    return B @ w


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


X, y, d = windows(train)
Xt, yt, dt = windows(test)
storm = yt < C.STORM_THRESHOLD

print(f"{'model':<36}{'RMSE':>8}{'storm':>8}")
for name, A, B in [
    ("linear, solar wind only", X, Xt),
    ("linear, solar wind + current Dst", np.hstack([X, d]), np.hstack([Xt, dt])),
]:
    p = fit_predict(A, y, B)
    print(f"{name:<36}{rmse(p, yt):>8.2f}{rmse(p[storm], yt[storm]):>8.2f}")
