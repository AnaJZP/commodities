"""Step 3: forecast accuracy, portfolio backtests, statistical tests and
robustness checks. Writes CSV and LaTeX tables to results/tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from blcx import config as C, backtest as B, evaluate as E

T = C.TABLES


def load():
    P = C.PROCESSED
    R = np.expm1(pd.read_csv(P / "returns_log.csv", index_col=0, parse_dates=True))
    fc = pd.read_csv(P / "forecasts.csv", parse_dates=["date"])
    cv = pd.read_csv(P / "cv_mse.csv", parse_dates=["refit"])
    return R, fc, cv


def forecast_table(R, fc):
    # historical-mean benchmark: expanding mean of each asset's past returns
    # Forecasts are judged on relative returns (each asset minus the cross-
    # sectional average). Benchmark: the expanding mean of each asset's past
    # relative return.
    rel = R.sub(R.mean(axis=1), axis=0)
    hist = rel.expanding(min_periods=36).mean().stack().rename("hist").reset_index()
    hist.columns = ["date", "asset", "hist"]
    rows, ics = {}, {}
    for m, g in fc.groupby("model"):
        g = g.dropna(subset=["target_xs"]).merge(hist, on=["date", "asset"], how="left")
        g = g.assign(target=g["target_xs"], pred=g["pred"] - g.groupby("date")["pred"].transform("mean"))
        rows[m], ics[m] = E.forecast_stats(g, bench_col="hist")
    tab = pd.DataFrame(rows).T
    tab.to_csv(T / "forecast_accuracy.csv", float_format="%.4f")
    pd.DataFrame(ics).to_csv(T / "rank_ic_monthly.csv")
    return tab


STRATS = {
    "EW": (B.rule_equal, {}),
    "IV (BL prior)": (B.rule_inverse_vol, {}),
    "MV-Hist": (B.rule_mv_hist, {}),
    "MV-XGB": (B.rule_mv_model, {"model": "xgb_full"}),
    "BL-Ridge": (B.rule_bl, {"model": "ridge_full"}),
    "BL-XGB (no GPR)": (B.rule_bl, {"model": "xgb_nogpr"}),
    "BL-XGB (global GPR)": (B.rule_bl, {"model": "xgb_globalgpr"}),
    "BL-XGB": (B.rule_bl, {"model": "xgb_full"}),
    "BL-XGB (HL Omega)": (B.rule_bl, {"model": "xgb_full", "omega": "he_litterman"}),
}


def main():
    R, fc, cv = load()
    print(forecast_table(R, fc).round(3).to_string())

    start = pd.Timestamp(C.OOS_START) - pd.offsets.MonthEnd(1)
    end = fc["date"].max() - pd.offsets.MonthEnd(1)     # last month with a realised target
    bt = B.Backtest(R, fc, cv, start, end)

    res = {}
    for name, (rule, kw) in STRATS.items():
        res[name] = bt.run(rule, **kw)
        print(f"  ran {name}")
    net = pd.DataFrame({k: v["net"] for k, v in res.items()})
    gross = pd.DataFrame({k: v["gross"] for k, v in res.items()})
    net.to_csv(T / "strategy_returns_net.csv")
    gross.to_csv(T / "strategy_returns_gross.csv")
    for k, v in res.items():
        v["weights"].to_csv(C.PROCESSED / f"weights_{k.replace(' ', '_').replace('(', '').replace(')', '')}.csv")

    perf = pd.DataFrame({k: E.perf(v["net"], v["turnover"]) for k, v in res.items()}).T
    for base in ("IV (BL prior)", "EW"):
        d, p = zip(*[E.sharpe_diff_test(net[k], net[base]) for k in net])
        perf[f"dSR vs {base.split()[0]}"] = d
        perf[f"p vs {base.split()[0]}"] = p
    perf.to_csv(T / "performance_net.csv", float_format="%.4f")
    print(perf.round(3).to_string())

    # contribution of the single best year
    gain = (net["BL-XGB"] - net["IV (BL prior)"]).groupby(net.index.year).sum()
    best = int(gain.idxmax())
    x = net[net.index.year != best]
    ex = {}
    for base in ("IV (BL prior)", "EW"):
        d, pv = E.sharpe_diff_test(x["BL-XGB"], x[base])
        ex[f"dSR vs {base}"], ex[f"p vs {base}"] = d, pv
    ex["best year"] = best
    ex["share of cumulative gain"] = gain.max() / gain.sum()
    pd.Series(ex).to_csv(T / "excluding_best_year.csv")
    gain.to_csv(T / "yearly_gain_vs_prior.csv", float_format="%.5f")
    print("Excluding best year:", pd.Series(ex).round(3).to_dict())

    # sub-periods
    periods = {"2003-2007": ("2003", "2007"), "2008-2012": ("2008", "2012"),
               "2013-2019": ("2013", "2019"), "2020-2023": ("2020", "2023")}
    sub = {}
    for lab, (a, b) in periods.items():
        x = net.loc[a:b]
        sub[lab] = x.mean() * 12 / (x.std() * np.sqrt(12))
    sub = pd.DataFrame(sub)
    sub.to_csv(T / "subperiod_sharpe.csv", float_format="%.4f")
    print(sub.round(2).to_string())

    # performance in months that follow a high reading of the GPR index
    gpr = pd.read_csv(C.PROCESSED / "gpr.csv", index_col=0, parse_dates=True)["GPR"]
    thr = gpr.loc[: C.OOS_START].quantile(0.8)
    signal = gpr.shift(1).reindex(net.index - pd.offsets.MonthEnd(1)).values  # known at formation
    hi = pd.Series(signal > thr, index=net.index)
    reg = pd.DataFrame({"High-GPR months: ann. return": net[hi].mean() * 12,
                        "Other months: ann. return": net[~hi].mean() * 12})
    # does geopolitical information help when geopolitics is tense?
    for k in ("BL-XGB (no GPR)", "BL-XGB (global GPR)", "IV (BL prior)"):
        d = (net["BL-XGB"] - net[k])
        reg.loc["BL-XGB", f"diff vs {k}: high, ann."] = d[hi].mean() * 12
        reg.loc["BL-XGB", f"diff vs {k}: high, NW t"] = E.nw_tstat(d[hi])
        reg.loc["BL-XGB", f"diff vs {k}: other, ann."] = d[~hi].mean() * 12
        reg.loc["BL-XGB", f"diff vs {k}: other, NW t"] = E.nw_tstat(d[~hi])
    reg.to_csv(T / "gpr_regime_returns.csv", float_format="%.4f")
    print(f"High-GPR formation months: {int(hi.sum())} of {len(hi)}")
    print(reg.round(3).to_string())

    # robustness of the main specification
    rob = []
    def add(label, base="IV (BL prior)", **kw):
        # each variation is tested against its own prior portfolio
        r = bt.run(B.rule_bl, model="xgb_full", **kw)
        p = E.perf(r["net"], r["turnover"])
        d, pv = E.sharpe_diff_test(r["net"], net[base])
        rob.append({"Variation": label, **p, "dSR vs IV": d, "p vs IV": pv})
    for s in (0.25, 0.5, 2.0, 4.0):
        add(f"Omega x {s}", omega_scale=s)
    for tau in (0.025, 0.1):
        add(f"tau = {tau}", tau=tau)
    for dl in (1.5, 5.0):
        add(f"delta = {dl}", delta=dl)
    add("Equal-weight prior (vs EW)", base="EW", prior="equal")
    r = res["BL-XGB"]
    for c in (0, 20):
        n = r["gross"] - c / 1e4 * r["turnover"]
        p = E.perf(n, r["turnover"])
        rob.append({"Variation": f"Cost {c} bps", **p})
    rob = pd.DataFrame(rob).set_index("Variation")
    rob.to_csv(T / "robustness.csv", float_format="%.4f")
    print(rob.round(3).to_string())


if __name__ == "__main__":
    main()
