"""Step 4: figures for the paper (PDF and PNG in results/figures)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from blcx import config as C, features as F

# Muted palette chosen to match the typeset page (checked for colour-blind
# separation of adjacent slots). Strategy and group colours stay fixed across
# figures, so the same series always has the same colour.
NAVY, OCHRE, TEAL, BRICK, PLUM, OLIVE, SKY, ROSE = (
    "#2b5d8a", "#d08c2e", "#3a9278", "#b5483f", "#7f63ad", "#a0a83a", "#4fa3c7", "#c97a9c")
SLOTS = [NAVY, OCHRE, TEAL, BRICK, PLUM, OLIVE, SKY, ROSE]
INK, INK2, GRID, MUTED = "#222222", "#5c5c5c", "#e4e4e4", "#9a9a9a"
STRAT_STYLE = {
    "BL-XGB": dict(color=NAVY, lw=2.0, ls="-", zorder=5),
    "BL-XGB (no GPR)": dict(color=TEAL, lw=1.1, ls="-", zorder=4),
    "MV-XGB": dict(color=BRICK, lw=1.1, ls="-", zorder=3),
    "IV (BL prior)": dict(color=INK2, lw=1.2, ls=(0, (4, 2)), zorder=2),
    "EW": dict(color=MUTED, lw=1.1, ls=(0, (1, 1.5)), zorder=1),
    "BL-Ridge": dict(color=OCHRE, lw=1.3, ls="-", zorder=4),
}
SECTOR_COLOR = {"Energy": BRICK, "Precious": OCHRE, "Industrial": NAVY, "Agriculture": TEAL}
SHAP_GROUPS = {"Carry and curve": NAVY, "Momentum": OCHRE, "Market and dollar": TEAL,
               "Geopolitical (global)": BRICK, "Geopolitical (producers)": PLUM, "Other": "#b8bec6"}
OTHER = ("Risk", "Value", "Sector")

from matplotlib import font_manager
for _f in ("texgyrepagella-regular.otf", "texgyrepagella-bold.otf", "texgyrepagella-italic.otf"):
    _p = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre") / _f
    if _p.exists():
        font_manager.fontManager.addfont(str(_p))
_FAMILY = "TeX Gyre Pagella" if any("Pagella" in f.name for f in font_manager.fontManager.ttflist) else "serif"
plt.rcParams.update({
    "font.family": _FAMILY, "font.size": 9, "mathtext.fontset": "stix",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlesize": 9,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.4, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
# With a LaTeX installation, typeset labels with Palatino (mathpazo), as in the
# manuscript, so that the PDF figures embed standard Type 1 fonts.
import shutil
if shutil.which("latex") and shutil.which("dvipng"):
    plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                         "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathpazo}"})
FIG = C.FIGURES


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def fig_wealth():
    net = pd.read_csv(C.TABLES / "strategy_returns_net.csv", index_col=0, parse_dates=True)
    show = ["EW", "IV (BL prior)", "MV-XGB", "BL-XGB (no GPR)", "BL-XGB"]
    w = (1 + net[show]).cumprod()
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for c in show[::-1]:
        ax.plot(w.index, w[c], label=c, **STRAT_STYLE[c])
    ax.set_yscale("log")
    ax.set_yticks([1, 1.5, 2, 3, 4, 5])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Growth of 1 USD (log scale, net of costs)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              handlelength=2.6, columnspacing=1.4)
    save(fig, "fig_wealth")


def fig_shap_time():
    sv = pd.read_csv(C.PROCESSED / "shap_oos.csv", parse_dates=["date"])
    feats = [f for f in F.ALL_FEATURES if f in sv.columns]
    a = sv[feats].abs()
    g = a.T.groupby(lambda f: F.FEATURE_GROUP[f]).sum().T
    g["year"] = sv["date"].dt.year
    share = g.groupby("year").mean()
    share = share.div(share.sum(axis=1), axis=0)[list(F.GROUPS)]
    share.to_csv(C.TABLES / "shap_group_share_by_year.csv", float_format="%.4f")
    plot = share.drop(columns=list(OTHER)).assign(Other=share[list(OTHER)].sum(axis=1))
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    bottom = np.zeros(len(plot))
    for col, colr in SHAP_GROUPS.items():
        ax.bar(plot.index, plot[col], bottom=bottom, color=colr, width=0.82,
               label=col, edgecolor="white", linewidth=0.6)
        bottom += plot[col].values
    ax.set_ylabel("Share of mean |SHAP|")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(plot.index.min() - 0.6, plot.index.max() + 0.6)
    ax.set_xticks([y for y in plot.index if y % 2 == 0])
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig_shap_groups_time")


def fig_shap_regime():
    """Importance of each group by sector, in calm versus tense months."""
    sv = pd.read_csv(C.PROCESSED / "shap_oos.csv", parse_dates=["date"])
    gpr = pd.read_csv(C.PROCESSED / "gpr.csv", index_col=0, parse_dates=True)["GPR"].shift(1)
    feats = [f for f in F.ALL_FEATURES if f in sv.columns]
    g = sv[feats].abs().T.groupby(lambda f: F.FEATURE_GROUP[f]).sum().T
    thr = gpr.loc[: C.OOS_START].quantile(0.8)       # threshold from pre-test data only
    tense = sv["date"].map(gpr) > thr
    rows = []
    for lab, mask in (("Calm months", ~tense), ("High-GPR months", tense)):
        x = g[mask.values].groupby(sv.loc[mask.values, "sector"]).mean()
        x = x.div(x.sum(axis=1), axis=0)
        x["regime"] = lab
        rows.append(x)
    tab = pd.concat(rows)
    tab.to_csv(C.TABLES / "shap_share_sector_regime.csv", float_format="%.4f")
    geo = ["Geopolitical (global)", "Geopolitical (producers)"]
    sectors = ["Energy", "Precious", "Industrial", "Agriculture"]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    xs = np.arange(len(sectors))
    wdt = 0.38
    for j, (lab, col) in enumerate((("Calm months", "#b8bec6"), ("High-GPR months", BRICK))):
        v = tab[tab["regime"] == lab].loc[sectors, geo].sum(axis=1)
        ax.bar(xs + (j - 0.5) * wdt, v, width=wdt - 0.02, color=col, label=lab)
        for x_, y_ in zip(xs + (j - 0.5) * wdt, v):
            lab_ = f"{100 * y_:.0f}\\%" if plt.rcParams["text.usetex"] else f"{y_:.0%}"
            ax.text(x_, y_ + 0.003, lab_, ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(xs, sectors)
    ax.set_ylabel("Geopolitical share of |SHAP|")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, max(0.14, float(tab[geo].sum(axis=1).max()) * 1.25))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "fig_shap_regime")
    return tab, thr


def fig_tilts():
    """Active sector weights of BL-XGB relative to its prior, with the GPR index."""
    w = pd.read_csv(C.PROCESSED / "weights_BL-XGB.csv", index_col=0, parse_dates=True)
    p = pd.read_csv(C.PROCESSED / "weights_IV_BL_prior.csv", index_col=0, parse_dates=True)
    sec = {c: C.UNIVERSE[c][2] for c in w.columns}
    act = (w - p).T.groupby(sec).sum().T[["Energy", "Precious", "Industrial", "Agriculture"]]
    act = act.rolling(6).mean()
    gpr = pd.read_csv(C.PROCESSED / "gpr.csv", index_col=0, parse_dates=True)["GPR"]
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.0), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for c in act.columns:
        axes[0].plot(act.index, act[c] * 100, color=SECTOR_COLOR[c], label=c, lw=1.3)
    axes[0].axhline(0, color=INK2, linewidth=0.6)
    axes[0].set_ylabel("Active weight vs prior (pp)\n6-month average")
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    gp = gpr.loc[act.index.min():act.index.max()]
    axes[1].fill_between(gp.index, gp, color="#d9dde3", lw=0)
    axes[1].plot(gp.index, gp, color=INK2, linewidth=0.9)
    axes[1].set_ylabel("GPR index")
    axes[1].set_ylim(0, None)
    save(fig, "fig_active_tilts")


def fig_ic():
    ic = pd.read_csv(C.TABLES / "rank_ic_monthly.csv", index_col=0, parse_dates=True)
    names = {"xgb_full": "XGBoost (all)", "xgb_nogpr": "XGBoost (no GPR)",
             "xgb_globalgpr": "XGBoost (global GPR)", "ridge_full": "Ridge"}
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    style = {"xgb_full": dict(color=NAVY, lw=1.8), "xgb_nogpr": dict(color=TEAL, lw=1.1),
             "xgb_globalgpr": dict(color=OCHRE, lw=1.1), "ridge_full": dict(color=INK2, lw=1.1, ls=(0, (4, 2)))}
    for c in [k for k in names if k in ic]:
        ax.plot(ic.index, ic[c].rolling(36).mean(), label=names[c], **style[c])
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_ylabel("Rank IC, 36-month mean")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.09), handlelength=2.6)
    save(fig, "fig_rank_ic")


def fig_post():
    """Post-sample stress test (only if scripts/06_post_sample.py has run)."""
    f = C.TABLES / "post_returns_net.csv"
    if not f.exists():
        return
    import matplotlib.dates as mdates
    net = pd.read_csv(f, index_col=0, parse_dates=True)
    cols = ["EW", "IV (BL prior)", "MV-XGB", "BL-Ridge", "BL-XGB"]
    w = (1 + net.loc["2023-05-31":, cols]).cumprod()
    w = pd.concat([pd.DataFrame(1.0, index=[pd.Timestamp("2023-04-30")], columns=cols), w])
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for c in cols[::-1]:
        ax.plot(w.index, w[c], label=c, **STRAT_STYLE[c])
    ax.set_ylabel("Growth of 1 USD (net of costs)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              handlelength=2.6, columnspacing=1.4)
    save(fig, "fig_post")


if __name__ == "__main__":
    fig_wealth()
    fig_shap_time()
    tab, thr = fig_shap_regime()
    print(f"High-GPR threshold (80th pct before test period): {thr:.1f}")
    print(tab.round(3).to_string())
    fig_tilts()
    fig_ic()
    fig_post()
    print("figures written to", FIG)
