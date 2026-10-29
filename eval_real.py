import os
from heliostream import train as T, evaluate as E
from heliostream.data import features as F
from heliostream.pipeline import load_dataset

db = os.environ.get("HELIO_DUCKDB")
if not db:
    raise SystemExit("Set HELIO_DUCKDB first.")
print("reading feature mart from", db)

model, norm, meta = T.load("hybrid")
df = load_dataset("warehouse", duckdb_path=db)
print(f"loaded {len(df)} hours")

dfe = F.engineer(df)
_, va, te = F.time_split(dfe)
rep, (mean, std, y, factors) = E.full_report(model, norm, va, te)
E.save_calibration(factors)
p1, p2 = E.save_plots(model, norm, te, factors, prefix="hybrid")

m, pe, ob = rep["model"], rep["persistence"], rep["obm_empirical"]
print("")
print(f"{'model':<16}{'RMSE':>8}{'storm':>10}{'MAE':>8}")
for name, r in [("hybrid", m), ("persistence", pe), ("obm-empirical", ob)]:
    sr = f"{r['rmse_storm']:.2f}" if r["rmse_storm"] else "n/a"
    print(f"{name:<16}{r['rmse_all']:>8.2f}{sr:>10}{r['mae_all']:>8.2f}")
print("")
print(f"coverage@90 conformal = {rep['conformal']['coverage_conformal']:.3f} (target 0.9)")
print("")
print("plots ->")
print(" ", p1)
print(" ", p2)
