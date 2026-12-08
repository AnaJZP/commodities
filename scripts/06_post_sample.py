"""Step 6: post-sample stress test on all 15 commodities, May 2023 to November 2026.

The futures archive ends in April 2023. Free proxies exist after that date for
every commodity in the study (see src/blcx/proxy.py):
  - the six LME base metals, gold and silver from Westmetall and FRED;
  - WTI, heating oil, natural gas, corn, wheat, soybeans and platinum from the
    front-month continuous futures on Yahoo Finance.
This script
  1. validates the proxies against the archive where both exist,
  2. calibrates the Yahoo-based proxies on that overlap (pre-May 2023 data only),
  3. appends the proxies to the archive from May 2023,
  4. reruns the walk-forward forecasts with exactly the same procedure
     (the design is frozen; models are re-estimated each December as in the
     main study), checks that pre-splice forecasts are unchanged, and
  5. evaluates all strategies of the main study after April 2023, including the
     geopolitical-regime comparison.
Nothing in the main results depends on this script.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from blcx import config as C, features as F, models as M, backtest as B, evaluate as E, proxy as PX

T = C.TABLES
SPLICE = pd.Timestamp("2023-05-31")       # first month whose return comes from a proxy
ASSETS = list(C.UNIVERSE)


def _val_row(name, src, a_r, p_r, a_c, p_c, lo):
    j = pd.concat([a_r, p_r], axis=1, keys=["a", "p"]).loc[lo:"2023-04-30"].dropna()
    c = pd.concat([a_c, p_c], axis=1, keys=["a", "p"]).loc[lo:"2023-04-30"].dropna()
    return {"Commodity": name, "Source": src, "Start": j.index.min().strftime("%Y-%m"), "Months": len(j),
            "Corr. returns": j["a"].corr(j["p"]),
            "Mean gap (ann.)": (j["p"] - j["a"]).mean() * 12,
            "Tracking error (ann.)": (j["p"] - j["a"]).std() * np.sqrt(12),
            "Corr. carry": c["a"].corr(c["p"]),
            "Mean carry archive": c["a"].mean(), "Mean carry proxy": c["p"].mean()}


def build_proxies(ar, ac):
    """All proxies on one monthly index, plus the validation and calibration tables."""
    mr, mr3, mc, mf = PX.build_proxy()                    # eight metals
    er, ec, ef = PX.build_proxy_eg_raw()                  # energy, grains, platinum
    rows = [_val_row(m, "LME/fixing", ar[m], mr[m], ac[m], mc[m], "2008-07-31") for m in PX.METALS]
    rows += [_val_row(n, "Front month", ar[n], er[n], ac[n], ec[n], PX.CAL_START.get(n, PX.CAL[0]))
             for n in PX.EG]
    val = pd.DataFrame(rows).set_index("Commodity").loc[ASSETS]
    val.to_csv(T / "post_proxy_validation.csv", float_format="%.4f")
    er_c, ec_c, par = PX.calibrate_eg(er, ec, ar, ac)
    pd.DataFrame(par).T.to_csv(T / "post_proxy_calibration.csv", float_format="%.5f")
    idx = pd.date_range("2000-01-31", PX.PROXY_END, freq="ME")
    ret = pd.concat([mr, er_c], axis=1).reindex(idx)[ASSETS]
    ret3 = pd.concat([mr3, er_c], axis=1).reindex(idx)[ASSETS]   # no third contract for the Yahoo proxies
    carry = pd.concat([mc, ec_c], axis=1).reindex(idx)[ASSETS]
    front = pd.concat([mf, ef], axis=1).reindex(idx)[ASSETS]
    return (ret, ret3, carry, front), val


def extended_series():
    rd = lambda f: pd.read_csv(C.PROCESSED / f, index_col=0, parse_dates=True)
    ar, ar3, ac, af = rd("returns_log.csv"), rd("returns3_log.csv"), rd("carry.csv"), rd("front_price.csv")
    (pr, pr3, pc, pf), val = build_proxies(ar, ac)
    idx = pd.date_range(ar.index.min(), PX.PROXY_END, freq="ME")
    post = idx >= SPLICE
    out = []
    for a, p, kind in ((ar, pr, "ret"), (ar3, pr3, "ret"), (ac, pc, "level"), (af, pf, "front")):
        e = a.reindex(idx).copy()
        e.loc[post, :] = np.nan
        for m in ASSETS:
            q = p[m].copy()
            if kind == "front":   # put the proxy on the archive's price scale
                q = q * (a[m] / p[m]).loc["2022-05-31":"2023-04-30"].median()
            e.loc[post, m] = q.reindex(idx[post]).values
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
        print(f"  {label} done", flush=True)
    fc = pd.concat(preds); cv = pd.concat(cvs)
    fc.to_csv(C.PROCESSED / "forecasts_extended.csv", index=False)
    cv.to_csv(C.PROCESSED / "cv_mse_extended.csv", index=False)

    # sanity: before the splice the forecasts must equal those of the main study
    main_fc = pd.read_csv(C.PROCESSED / "forecasts.csv", parse_dates=["date"])
    chk = main_fc.merge(fc, on=["model", "date", "asset"], suffixes=("_m", "_e"))
    chk = chk[chk["date"] < SPLICE - pd.offsets.MonthEnd(1)]
    print(f"Pre-splice forecast check: max |diff| = {np.abs(chk.pred_m - chk.pred_e).max():.2e} over {len(chk)} rows")

    # forecast quality after April 2023
    post = fc[(fc["date"] >= SPLICE - pd.offsets.MonthEnd(1)) & fc["target"].notna()].copy()
    frows = {}
    for m, g in post.groupby("model"):
        st, ic = E.forecast_stats(g.assign(target=g["target_xs"]))
        frows[m] = {"Rank IC (mean)": st["Rank IC (mean)"], "Rank IC t": st["Rank IC t"],
                    "Hit rate (%)": st["Hit rate (%)"], "Months": g["date"].nunique()}
    ftab = pd.DataFrame(frows).T
    ftab.to_csv(T / "post_forecast.csv", float_format="%.4f")
    print(ftab.round(3).to_string())

    # portfolios on all 15 commodities, full period, then split at the splice
    R = np.expm1(er[ASSETS])
    start = pd.Timestamp(C.OOS_START) - pd.offsets.MonthEnd(1)
    end = fc["date"].max() - pd.offsets.MonthEnd(1)
    bt = B.Backtest(R, fc, cv, start, end)
    strats = {"EW": (B.rule_equal, {}), "IV (BL prior)": (B.rule_inverse_vol, {}),
              "MV-Hist": (B.rule_mv_hist, {}),
              "MV-XGB": (B.rule_mv_model, {"model": "xgb_full"}),
              "BL-Ridge": (B.rule_bl, {"model": "ridge_full"}),
              "BL-XGB (no GPR)": (B.rule_bl, {"model": "xgb_nogpr"}),
              "BL-XGB (global GPR)": (B.rule_bl, {"model": "xgb_globalgpr"}),
              "BL-XGB": (B.rule_bl, {"model": "xgb_full"}),
              "BL-XGB (HL Omega)": (B.rule_bl, {"model": "xgb_full", "omega": "he_litterman"})}
    res = {k: bt.run(r, **kw) for k, (r, kw) in strats.items()}
    net = pd.DataFrame({k: v["net"] for k, v in res.items()})
    to = pd.DataFrame({k: v["turnover"] for k, v in res.items()})
    net.to_csv(T / "post_returns_net.csv")
    main_net = pd.read_csv(T / "strategy_returns_net.csv", index_col=0, parse_dates=True)
    common = main_net.index.intersection(net.loc[:"2023-04-30"].index)
    print(f"Pre-splice portfolio check: max |diff| = {np.abs(main_net.loc[common, net.columns] - net.loc[common]).max().max():.2e}")
    rows = []
    for lab, sl in (("Pre", slice(None, "2023-04-30")), ("Post", slice("2023-05-31", None))):
        for k in net:
            p = E.perf(net.loc[sl, k], to.loc[sl, k])
            d, pv = E.sharpe_diff_test(net.loc[sl, k], net.loc[sl, "IV (BL prior)"])
            rows.append({"Period": lab, "Strategy": k, **p, "dSR vs IV": d, "p vs IV": pv,
                         "Months": int(net.loc[sl, k].notna().sum())})
    ptab = pd.DataFrame(rows)
    ptab.to_csv(T / "post_performance.csv", index=False, float_format="%.4f")
    print(ptab[["Period", "Strategy", "Ann. return", "Ann. vol", "Sharpe", "Max DD", "Turnover",
                "dSR vs IV", "p vs IV", "Months"]].round(3).to_string())

    # geopolitical regimes after April 2023 (same threshold and timing as step 3)
    g = gpr["GPR"]
    thr = g.loc[: C.OOS_START].quantile(0.8)
    pn = net.loc["2023-05-31":]
    hi = pd.Series(g.shift(1).reindex(pn.index - pd.offsets.MonthEnd(1)).values > thr, index=pn.index)
    reg = {"High-GPR months": int(hi.sum()), "Other months": int((~hi).sum())}
    for k in ("BL-XGB (no GPR)", "BL-XGB (global GPR)", "IV (BL prior)"):
        d = pn["BL-XGB"] - pn[k]
        reg[f"diff vs {k}: high, ann."] = d[hi].mean() * 12
        reg[f"diff vs {k}: high, NW t"] = E.nw_tstat(d[hi])
        reg[f"diff vs {k}: all, ann."] = d.mean() * 12
        reg[f"diff vs {k}: all, NW t"] = E.nw_tstat(d)
    reg = pd.Series(reg)
    reg.to_csv(T / "post_regime.csv", header=["value"], float_format="%.5f")
    print(reg.round(3).to_string())

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib
    importlib.import_module("04_figures").fig_post()


if __name__ == "__main__":
    main()
