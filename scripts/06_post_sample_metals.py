"""Step 6: post-sample stress test on metals, May 2023 to November 2026.

The futures archive ends in April 2023. For the eight metals (gold, silver and
the six LME base metals) free proxies exist up to November 2026 (see
src/blcx/proxy.py). This script
  1. validates the proxies against the archive where both exist (2008-2023),
  2. appends the proxies to the archive for those eight metals from May 2023,
  3. reruns the walk-forward forecasts with exactly the same procedure
     (the design is frozen; models are simply re-estimated each December
     as in the main study), and
  4. evaluates Black-Litterman portfolios on the metals before and after
     April 2023.
Nothing in the main results depends on this script.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from blcx import config as C, features as F, models as M, backtest as B, evaluate as E, proxy as PX

T = C.TABLES
SPLICE = pd.Timestamp("2023-05-31")       # first month whose return comes from the proxy


def validation_table(ar, ar3, ac, pr, pr3, pc):
    rows = []
    for m in PX.METALS:
        j = pd.concat([ar[m], pr[m]], axis=1, keys=["a", "p"]).loc["2008-07-31":"2023-04-30"].dropna()
        c = pd.concat([ac[m], pc[m]], axis=1, keys=["a", "p"]).loc["2008-07-31":"2023-04-30"].dropna()
        rows.append({"Metal": m, "Months": len(j),
                     "Corr. returns": j["a"].corr(j["p"]),
                     "Mean gap (ann.)": (j["p"] - j["a"]).mean() * 12,
                     "Tracking error (ann.)": (j["p"] - j["a"]).std() * np.sqrt(12),
                     "Corr. carry": c["a"].corr(c["p"]),
                     "Mean carry archive": c["a"].mean(), "Mean carry proxy": c["p"].mean()})
    tab = pd.DataFrame(rows).set_index("Metal")
    tab.to_csv(T / "post_proxy_validation.csv", float_format="%.4f")
    return tab


def extended_series():
    rd = lambda f: pd.read_csv(C.PROCESSED / f, index_col=0, parse_dates=True)
    ar, ar3, ac, af = rd("returns_log.csv"), rd("returns3_log.csv"), rd("carry.csv"), rd("front_price.csv")
    pr, pr3, pc, pf = PX.build_proxy()
    val = validation_table(ar, ar3, ac, pr, pr3, pc)
    idx = pd.date_range(ar.index.min(), PX.PROXY_END, freq="ME")
    out = []
    for a, p, kind in ((ar, pr, "ret"), (ar3, pr3, "ret"), (ac, pc, "level"), (af, pf, "front")):
        e = a.reindex(idx).copy()
        e.loc[e.index >= SPLICE, :] = np.nan
        for m in PX.METALS:
            q = p[m].copy()
            if kind == "front":   # put the proxy on the archive's price scale
                q = q * (a[m] / p[m]).loc["2022-05-31":"2023-04-30"].median()
            e.loc[e.index >= SPLICE, m] = q.reindex(e.index[e.index >= SPLICE]).values
        out.append(e)
    return out, val


def main():
    np.random.seed(C.SEED)
    (er, er3, ec, ef), val = extended_series()
    print(val.round(3).to_string())
    gpr = pd.read_csv(C.PROCESSED / "gpr.csv", index_col=0, parse_dates=True)
    usd = pd.read_csv(C.PROCESSED / "usd.csv", index_col=0, parse_dates=True)["USD"]
    panel = F.build_panel(er, er3, ec, ef, gpr, usd)
    panel, inter = F.add_interactions(panel)
    print(f"Extended panel: {len(panel)} rows to {panel['date'].max():%Y-%m}")

    no_geo = [f for f in F.ALL_FEATURES if f not in F.GEO]
    global_only = [f for f in F.ALL_FEATURES if f not in F.GEO_PROD]
    runs = [("xgb_full", M.XGBModel, F.ALL_FEATURES), ("xgb_nogpr", M.XGBModel, no_geo),
            ("xgb_globalgpr", M.XGBModel, global_only), ("ridge_full", M.RidgeModel, F.ALL_FEATURES + inter)]
    preds, cvs = [], []
    for label, cls, feats in runs:
        p, cv, _ = M.walk_forward(panel, cls, feats, label=label, log=lambda *a: None)
        preds.append(p); cvs.append(cv)
        print(f"  {label} done")
    fc = pd.concat(preds); cv = pd.concat(cvs)
    fc.to_csv(C.PROCESSED / "forecasts_extended.csv", index=False)
    cv.to_csv(C.PROCESSED / "cv_mse_extended.csv", index=False)

    # sanity: before the splice the forecasts must equal those of the main study
    main_fc = pd.read_csv(C.PROCESSED / "forecasts.csv", parse_dates=["date"])
    chk = main_fc.merge(fc, on=["model", "date", "asset"], suffixes=("_m", "_e"))
    chk = chk[chk["date"] < SPLICE - pd.offsets.MonthEnd(1)]
    print(f"Pre-splice forecast check: max |diff| = {np.abs(chk.pred_m - chk.pred_e).max():.2e} over {len(chk)} rows")

    # forecast quality on the metals after April 2023 (relative to the 8-metal mean)
    post = fc[(fc["date"] >= SPLICE - pd.offsets.MonthEnd(1)) & fc["target"].notna()].copy()
    post["pred"] = post["pred"] - post.groupby(["model", "date"])["pred"].transform("mean")
    frows = {}
    for m, g in post.groupby("model"):
        st, ic = E.forecast_stats(g.assign(target=g["target_xs"]))
        frows[m] = {"Rank IC (mean)": st["Rank IC (mean)"], "Rank IC t": st["Rank IC t"],
                    "Hit rate (%)": st["Hit rate (%)"], "Months": g["date"].nunique()}
    ftab = pd.DataFrame(frows).T
    ftab.to_csv(T / "post_forecast.csv", float_format="%.4f")
    print(ftab.round(3).to_string())

    # portfolios on the eight metals, full period, then split
    R = np.expm1(er[PX.METALS])
    start = pd.Timestamp(C.OOS_START) - pd.offsets.MonthEnd(1)
    end = fc["date"].max() - pd.offsets.MonthEnd(1)
    bt = B.Backtest(R, fc, cv, start, end)
    strats = {"EW": (B.rule_equal, {}), "IV (BL prior)": (B.rule_inverse_vol, {}),
              "MV-XGB": (B.rule_mv_model, {"model": "xgb_full"}),
              "BL-Ridge": (B.rule_bl, {"model": "ridge_full"}),
              "BL-XGB (no GPR)": (B.rule_bl, {"model": "xgb_nogpr"}),
              "BL-XGB (global GPR)": (B.rule_bl, {"model": "xgb_globalgpr"}),
              "BL-XGB": (B.rule_bl, {"model": "xgb_full"})}
    res = {k: bt.run(r, **kw) for k, (r, kw) in strats.items()}
    net = pd.DataFrame({k: v["net"] for k, v in res.items()})
    to = pd.DataFrame({k: v["turnover"] for k, v in res.items()})
    net.to_csv(T / "post_metals_returns_net.csv")
    rows = []
    for lab, sl in (("Pre", slice(None, "2023-04-30")), ("Post", slice("2023-05-31", None))):
        for k in net:
            p = E.perf(net.loc[sl, k], to.loc[sl, k])
            d, pv = E.sharpe_diff_test(net.loc[sl, k], net.loc[sl, "IV (BL prior)"])
            rows.append({"Period": lab, "Strategy": k, **p, "dSR vs IV": d, "p vs IV": pv,
                         "Months": int(net.loc[sl, k].notna().sum())})
    ptab = pd.DataFrame(rows)
    ptab.to_csv(T / "post_metals_performance.csv", index=False, float_format="%.4f")
    print(ptab[["Period", "Strategy", "Ann. return", "Ann. vol", "Sharpe", "Max DD", "Turnover",
                "dSR vs IV", "p vs IV", "Months"]].round(3).to_string())

    # figure: growth of one dollar after April 2023
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib
    importlib.import_module("04_figures").fig_post_metals()


if __name__ == "__main__":
    main()
