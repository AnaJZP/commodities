"""Step 5: LaTeX tables and a macro file with every number quoted in the text.

Writes results/latex/*.tex (table bodies) and results/latex/numbers.tex (one
LaTeX macro per number reported in the manuscript), so that no result in the
manuscript is typed by hand.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from blcx import config as C

T = C.TABLES
OUT = C.ROOT / "results" / "latex"
OUT.mkdir(parents=True, exist_ok=True)


def pct(x, d=1):
    return f"{100 * x:.{d}f}".replace("-", "$-$")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


def pval(p):
    return "---" if pd.isna(p) else (f"{p:.3f}" if p >= 0.001 else "$<$0.001")


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)


def table_data():
    d = pd.read_csv(T / "data_validation.csv", index_col=0)
    rows = []
    for c, r in d.iterrows():
        rows.append(f"{c} & {r['Sector']} & {r['First return']} & {pct(r['Mean (ann.)'])} & "
                    f"{pct(r['Vol (ann.)'])} & {r['Corr. with spot']:.3f} & "
                    f"{pct(r['Futures minus spot (ann.)'])} & {pct(r['Mean carry (ann.)'])} \\\\")
    write("tab_data", "\n".join(rows))


def table_forecast():
    f = pd.read_csv(T / "forecast_accuracy.csv", index_col=0)
    names = {"xgb_full": "XGBoost, all predictors", "xgb_globalgpr": "XGBoost, global GPR only",
             "xgb_nogpr": "XGBoost, no GPR", "ridge_full": "Ridge, all predictors"}
    rows = []
    for k, lab in names.items():
        r = f.loc[k]
        rows.append(f"{lab} & {num(r['R2 vs zero (%)'])} & {num(r['CW t (zero)'])} & "
                    f"{num(r['R2 vs hist. mean (%)'])} & {num(r['CW t (hist. mean)'])} & "
                    f"{num(r['Rank IC (mean)'], 3)} & {num(r['Rank IC t'])} & "
                    f"{num(r['Hit rate (%)'], 1)} \\\\")
    write("tab_forecast", "\n".join(rows))
    return f


def table_perf():
    p = pd.read_csv(T / "performance_net.csv", index_col=0)
    rows = []
    for k, r in p.iterrows():
        lab = k.replace("Omega", r"$\Omega$")
        if k == "BL-XGB":
            lab = r"\textbf{BL-XGB}"
        rows.append(f"{lab} & {pct(r['Ann. return'])} & {pct(r['Ann. vol'])} & {num(r['Sharpe'])} & "
                    f"{num(r['Sortino'])} & {pct(r['Max DD'])} & {num(r['Turnover'], 1)} & "
                    f"{num(r['dSR vs IV'])} & {pval(r['p vs IV'])} & "
                    f"{num(r['dSR vs EW'])} & {pval(r['p vs EW'])} \\\\")
    write("tab_perf", "\n".join(rows))
    return p


def table_sub():
    s = pd.read_csv(T / "subperiod_sharpe.csv", index_col=0)
    rows = [f"{k.replace('Omega', r'$\Omega$')} & " + " & ".join(num(v) for v in r.values) + " \\\\"
            for k, r in s.iterrows()]
    write("tab_sub", "\n".join(rows))
    return s


def table_regime():
    g = pd.read_csv(T / "gpr_regime_returns.csv", index_col=0)
    rows = [f"{k.replace('Omega', r'$\Omega$')} & {pct(r['High-GPR months: ann. return'])} & "
            f"{pct(r['Other months: ann. return'])} \\\\" for k, r in g.iterrows()]
    write("tab_regime", "\n".join(rows))
    b = g.loc["BL-XGB"]
    rows2 = []
    for k in ("BL-XGB (no GPR)", "BL-XGB (global GPR)", "IV (BL prior)"):
        rows2.append(f"BL-XGB minus {k} & {pct(b[f'diff vs {k}: high, ann.'], 2)} & "
                     f"{num(b[f'diff vs {k}: high, NW t'])} & {pct(b[f'diff vs {k}: other, ann.'], 2)} & "
                     f"{num(b[f'diff vs {k}: other, NW t'])} \\\\")
    write("tab_regime_diff", "\n".join(rows2))
    return g


def table_rob():
    r = pd.read_csv(T / "robustness.csv", index_col=0)
    rows = []
    for k, x in r.iterrows():
        lab = k.replace("Omega", r"$\Omega$").replace("tau", r"$\tau$").replace("delta", r"$\delta$").replace(" x ", r" $\times$ ")
        rows.append(f"{lab} & {pct(x['Ann. return'])} & {pct(x['Ann. vol'])} & {num(x['Sharpe'])} & "
                    f"{pct(x['Max DD'])} & {num(x['Turnover'], 1)} & "
                    f"{'---' if pd.isna(x['dSR vs IV']) else num(x['dSR vs IV'])} & {pval(x['p vs IV'])} \\\\")
    write("tab_rob", "\n".join(rows))


def table_producers():
    rows = [f"{c} & {C.UNIVERSE[c][2]} & {', '.join(v)} \\\\" for c, v in C.PRODUCERS.items()]
    write("tab_producers", "\n".join(rows))


def table_hyper():
    h = pd.read_csv(T / "hyperparameters.csv")
    h = h[h["model"] == "xgb_full"]
    rows = []
    for col in ("max_depth", "n_estimators", "learning_rate", "min_child_weight", "reg_lambda"):
        vc = h[col].value_counts().sort_index()
        rows.append(col.replace("_", r"\_") + " & " + "; ".join(f"{k:g} ({v})" for k, v in vc.items()) + " \\\\")
    write("tab_hyper", "\n".join(rows))


def macros(f, p, s, g):
    m = {}
    def put(k, v):
        m[k] = v
    for key, lab in (("BL", "BL-XGB"), ("IV", "IV (BL prior)"), ("EW", "EW"), ("MVX", "MV-XGB"),
                     ("NoG", "BL-XGB (no GPR)"), ("Glob", "BL-XGB (global GPR)"),
                     ("Ridge", "BL-Ridge"), ("HL", "BL-XGB (HL Omega)"), ("MVH", "MV-Hist")):
        r = p.loc[lab]
        put(f"SR{key}", num(r["Sharpe"]))
        put(f"Ret{key}", pct(r["Ann. return"]))
        put(f"Vol{key}", pct(r["Ann. vol"]))
        put(f"MDD{key}", pct(-r["Max DD"]))
        put(f"TO{key}", num(r["Turnover"], 1))
        put(f"dSRiv{key}", num(r["dSR vs IV"]))
        put(f"pIV{key}", pval(r["p vs IV"]))
        put(f"dSRew{key}", num(r["dSR vs EW"]))
        put(f"pEW{key}", pval(r["p vs EW"]))
    for key, lab in (("Full", "xgb_full"), ("NoG", "xgb_nogpr"), ("Glob", "xgb_globalgpr"), ("Ridge", "ridge_full")):
        r = f.loc[lab]
        put(f"RtwoZ{key}", num(r["R2 vs zero (%)"]))
        put(f"RtwoH{key}", num(r["R2 vs hist. mean (%)"]))
        put(f"CWH{key}", num(r["CW t (hist. mean)"]))
        put(f"CWZ{key}", num(r["CW t (zero)"]))
        put(f"IC{key}", num(r["Rank IC (mean)"], 3))
        put(f"ICt{key}", num(r["Rank IC t"]))
    b = g.loc["BL-XGB"]
    put("HighDiffNoG", pct(b["diff vs BL-XGB (no GPR): high, ann."], 1))
    put("HighDiffNoGt", num(b["diff vs BL-XGB (no GPR): high, NW t"]))
    put("OtherDiffNoG", pct(b["diff vs BL-XGB (no GPR): other, ann."], 1))
    put("OtherDiffNoGt", num(b["diff vs BL-XGB (no GPR): other, NW t"]))
    put("HighDiffGlob", pct(b["diff vs BL-XGB (global GPR): high, ann."], 1))
    put("HighDiffGlobt", num(b["diff vs BL-XGB (global GPR): high, NW t"]))
    put("HighRetBL", pct(b["High-GPR months: ann. return"]))
    put("HighRetIV", pct(g.loc["IV (BL prior)", "High-GPR months: ann. return"]))
    put("HighRetNoG", pct(g.loc["BL-XGB (no GPR)", "High-GPR months: ann. return"]))
    put("SubAearlyBL", num(s.loc["BL-XGB", "2003-2007"]))
    put("SubAearlyIV", num(s.loc["IV (BL prior)", "2003-2007"]))
    put("SubCmidBL", num(s.loc["BL-XGB", "2013-2019"]))
    put("SubCmidIV", num(s.loc["IV (BL prior)", "2013-2019"]))
    rob = pd.read_csv(T / "robustness.csv", index_col=0)
    put("RobMinp", pval(rob["p vs IV"].min()))
    put("RobMaxp", pval(rob["p vs IV"].max()))
    put("RobMindSR", num(rob["dSR vs IV"].min()))
    put("RobMaxdSR", num(rob["dSR vs IV"].max()))
    put("SRcostTwenty", num(rob.loc["Cost 20 bps", "Sharpe"]))
    sh = pd.read_csv(T / "shap_share_sector_regime.csv", index_col=0)
    geo = sh[["Geopolitical (global)", "Geopolitical (producers)"]].sum(axis=1)
    put("GeoShareMin", pct(geo.min(), 0))
    put("GeoShareMax", pct(geo.max(), 0))
    yr = pd.read_csv(T / "shap_group_share_by_year.csv", index_col=0)
    put("CarryMomShare", pct((yr["Carry and curve"] + yr["Momentum"]).mean(), 0))
    gpr = pd.read_csv(C.PROCESSED / "gpr.csv", index_col=0, parse_dates=True)["GPR"]
    thr = gpr.loc[: C.OOS_START].quantile(0.8)
    net = pd.read_csv(T / "strategy_returns_net.csv", index_col=0, parse_dates=True)
    sig = gpr.shift(1).reindex(net.index - pd.offsets.MonthEnd(1)).values
    put("NHigh", str(int((sig > thr).sum())))
    put("NMonths", str(len(net)))
    put("GPRthr", f"{thr:.0f}")
    put("OOSfirst", f"{net.index.min():%B %Y}")
    put("OOSlast", f"{net.index.max():%B %Y}")
    ex = pd.read_csv(T / "excluding_best_year.csv", index_col=0).iloc[:, 0]
    put("BestYear", str(int(float(ex["best year"]))))
    put("BestYearShare", pct(float(ex["share of cumulative gain"]), 0))
    put("dSRexIV", num(float(ex["dSR vs IV (BL prior)"])))
    put("pexIV", pval(float(ex["p vs IV (BL prior)"])))
    put("dSRexEW", num(float(ex["dSR vs EW"])))
    put("pexEW", pval(float(ex["p vs EW"])))
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    write("numbers", "% Auto-generated by scripts/05_latex_tables.py. Do not edit.\n" + "\n".join(lines) + "\n")


def tables_post():
    """Post-sample stress test (written only if step 6 has run)."""
    if not (T / "post_performance.csv").exists():
        return
    v = pd.read_csv(T / "post_proxy_validation.csv", index_col=0)
    src = {"LME/fixing": "A", "Front month": "B"}
    rows = [f"{m} & {src[r['Source']]} & {r['Start']} & {r['Corr. returns']:.3f} & {pct(r['Mean gap (ann.)'])} & "
            f"{pct(r['Tracking error (ann.)'])} & {r['Corr. carry']:.3f} & {pct(r['Mean carry archive'])} & "
            f"{pct(r['Mean carry proxy'])} \\\\" for m, r in v.iterrows()]
    write("tab_post_validation", "\n".join(rows))
    p = pd.read_csv(T / "post_performance.csv")
    q = p[p["Period"] == "Post"]
    rows = []
    for _, r in q.iterrows():
        k = r["Strategy"]
        name = r"\textbf{BL-XGB}" if k == "BL-XGB" else k.replace("Omega", r"$\Omega$")
        dsr = "---" if k == "IV (BL prior)" else num(r["dSR vs IV"])
        pv = "---" if k == "IV (BL prior)" else pval(r["p vs IV"])
        rows.append(f"{name} & {pct(r['Ann. return'])} & {pct(r['Ann. vol'])} & {num(r['Sharpe'])} & "
                    f"{pct(r['Max DD'])} & {num(r['Turnover'], 1)} & {dsr} & {pv} \\\\")
    write("tab_post_perf", "\n".join(rows))
    f = pd.read_csv(T / "post_forecast.csv", index_col=0)
    names = {"xgb_full": "XGBoost, all predictors", "xgb_globalgpr": "XGBoost, global GPR only",
             "xgb_nogpr": "XGBoost, no GPR", "ridge_full": "Ridge, all predictors"}
    rows = [f"{lab} & {num(f.loc[k, 'Rank IC (mean)'], 3)} & {num(f.loc[k, 'Rank IC t'])} & "
            f"{num(f.loc[k, 'Hit rate (%)'], 1)} \\\\" for k, lab in names.items()]
    write("tab_post_forecast", "\n".join(rows))
    m = {}
    g = lambda per, st, col: p[(p.Period == per) & (p.Strategy == st)][col].iloc[0]
    for key, st in (("BL", "BL-XGB"), ("IV", "IV (BL prior)"), ("EW", "EW"), ("MVX", "MV-XGB"),
                    ("NoG", "BL-XGB (no GPR)"), ("Glob", "BL-XGB (global GPR)"), ("HL", "BL-XGB (HL Omega)"),
                    ("Ridge", "BL-Ridge"), ("MVH", "MV-Hist")):
        m[f"PostSR{key}"] = num(g("Post", st, "Sharpe"))
        m[f"PostRet{key}"] = pct(g("Post", st, "Ann. return"))
        m[f"PostVol{key}"] = pct(g("Post", st, "Ann. vol"))
        m[f"PostTO{key}"] = num(g("Post", st, "Turnover"), 1)
        m[f"PostDD{key}"] = pct(-g("Post", st, "Max DD"))
        if st != "IV (BL prior)":
            m[f"PostdSR{key}"] = num(g("Post", st, "dSR vs IV"))
            m[f"Postp{key}"] = pval(g("Post", st, "p vs IV"))
    m["PostMonths"] = str(int(g("Post", "BL-XGB", "Months")))
    for k, lab in (("Full", "xgb_full"), ("NoG", "xgb_nogpr"), ("Glob", "xgb_globalgpr"), ("Ridge", "ridge_full")):
        m[f"PostIC{k}"] = num(f.loc[lab, "Rank IC (mean)"], 3)
        m[f"PostICt{k}"] = num(f.loc[lab, "Rank IC t"])
    for grp, lab in (("A", "LME/fixing"), ("B", "Front month")):
        w = v[v["Source"] == lab]
        m[f"ProxyCorrMin{grp}"] = f"{w['Corr. returns'].min():.2f}"
        m[f"ProxyCorrMax{grp}"] = f"{w['Corr. returns'].max():.2f}"
        m[f"ProxyCarryCorrMin{grp}"] = f"{w['Corr. carry'].min():.2f}"
        m[f"ProxyCarryCorrMax{grp}"] = f"{w['Corr. carry'].max():.2f}"
        m[f"ProxyGapMax{grp}"] = pct(w["Mean gap (ann.)"].abs().max())
    rg = pd.read_csv(T / "post_regime.csv", index_col=0)["value"]
    m["PostNHigh"] = str(int(rg["High-GPR months"]))
    for k, lab in (("NoG", "BL-XGB (no GPR)"), ("Glob", "BL-XGB (global GPR)"), ("IV", "IV (BL prior)")):
        m[f"PostHighDiff{k}"] = pct(rg[f"diff vs {lab}: high, ann."], 2)
        m[f"PostHighDiff{k}t"] = num(rg[f"diff vs {lab}: high, NW t"])
    with open(OUT / "numbers.tex", "a") as fh:
        fh.write("\n".join(f"\\newcommand{{\\{k}}}{{{x}}}" for k, x in m.items()) + "\n")


if __name__ == "__main__":
    table_data()
    f = table_forecast()
    p = table_perf()
    s = table_sub()
    g = table_regime()
    table_rob()
    table_producers()
    table_hyper()
    macros(f, p, s, g)
    tables_post()
    print("LaTeX tables written to", OUT)
