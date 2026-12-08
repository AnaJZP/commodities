"""Predictors for next-month commodity futures returns.

Every feature dated t uses information available at the end of month t.
The geopolitical risk index for month t is published in the first days of
t+1, so it enters with a one-month lag to avoid any look-ahead.
"""
import numpy as np
import pandas as pd

from . import config as C

GROUPS = {
    "Carry and curve": ["carry", "carry_rank", "carry_chg3", "basis_mom12"],
    "Momentum": ["mom1", "mom3", "mom6", "mom12", "mom12_rank"],
    "Risk": ["vol12"],
    "Value": ["value5y"],
    "Market and dollar": ["mkt1", "mkt12", "mkt_vol12", "usd1", "usd12"],
    "Geopolitical (global)": ["gpr_log", "gpr_chg1", "gpr_z12", "gprt_log", "gpra_log",
                              "gpr_acts_threats"],
    "Geopolitical (producers)": ["cgpr_log", "cgpr_chg3", "cgpr_z12", "cgpr_rank"],
    "Sector": ["sec_Energy", "sec_Precious", "sec_Industrial", "sec_Agriculture"],
}
GEO_GLOBAL = GROUPS["Geopolitical (global)"]
GEO_PROD = GROUPS["Geopolitical (producers)"]
GEO = GEO_GLOBAL + GEO_PROD
ALL_FEATURES = [f for g in GROUPS.values() for f in g]
FEATURE_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}


def _rank(df):
    return df.rank(axis=1, pct=True)


def build_panel(ret_log, ret3_log, carry, front, gpr, usd):
    idx = ret_log.index
    simple = np.expm1(ret_log)
    feats = {}
    feats["carry"] = carry
    feats["carry_rank"] = _rank(carry)
    feats["carry_chg3"] = carry - carry.shift(3)
    feats["basis_mom12"] = ret_log.rolling(12).sum() - ret3_log.rolling(12).sum()
    for k in (1, 3, 6, 12):
        feats[f"mom{k}"] = ret_log.rolling(k).sum()
    feats["mom12_rank"] = _rank(feats["mom12"])
    feats["vol12"] = ret_log.rolling(12).std()
    lp = np.log(front)
    feats["value5y"] = lp.shift(54).rolling(13).mean() - lp
    cg = np.log(gpr[[f"CGPR_{c}" for c in ret_log.columns]].reindex(idx).shift(1))
    cg.columns = ret_log.columns
    feats["cgpr_log"] = cg
    feats["cgpr_chg3"] = cg - cg.shift(3)
    feats["cgpr_z12"] = (cg - cg.rolling(12).mean()) / cg.rolling(12).std()
    feats["cgpr_rank"] = _rank(cg)

    mkt = ret_log.mean(axis=1)
    usd_l = np.log(usd.reindex(idx))
    g = gpr.reindex(idx).shift(1)          # publication lag
    common = pd.DataFrame(index=idx)
    common["mkt1"] = mkt
    common["mkt12"] = mkt.rolling(12).sum()
    common["mkt_vol12"] = mkt.rolling(12).std()
    common["usd1"] = usd_l.diff()
    common["usd12"] = usd_l.diff(12)
    common["gpr_log"] = np.log(g["GPR"])
    common["gpr_chg1"] = np.log(g["GPR"]).diff()
    lg = np.log(g["GPR"])
    common["gpr_z12"] = (lg - lg.rolling(12).mean()) / lg.rolling(12).std()
    common["gprt_log"] = np.log(g["GPRT"])
    common["gpra_log"] = np.log(g["GPRA"])
    common["gpr_acts_threats"] = np.log(g["GPRA"]) - np.log(g["GPRT"])

    long = []
    for c in ret_log.columns:
        d = pd.DataFrame({k: v[c] for k, v in feats.items()}, index=idx)
        d = d.join(common)
        sector = C.UNIVERSE[c][2]
        for s in ("Energy", "Precious", "Industrial", "Agriculture"):
            d[f"sec_{s}"] = float(sector == s)
        d["asset"] = c
        d["sector"] = sector
        d["target"] = simple[c].shift(-1)          # return earned over t -> t+1
        d["ret_now"] = simple[c]
        long.append(d)
    panel = pd.concat(long).reset_index().rename(columns={"index": "date"})
    panel = panel.sort_values(["date", "asset"]).reset_index(drop=True)
    # keep rows where the asset trades and the core signals exist
    panel = panel[panel["ret_now"].notna() & panel["mom12"].notna() & panel["carry"].notna()]
    panel = panel.reset_index(drop=True)
    # Relative (cross-sectionally demeaned) target. With a fully invested
    # portfolio only relative returns matter for the weights, and the level
    # of the views is anchored to the equilibrium returns instead.
    panel["target_xs"] = panel["target"] - panel.groupby("date")["target"].transform("mean")
    # Training target scaled by each asset's own volatility, so that natural
    # gas does not dominate the loss simply because it is the most volatile.
    panel["scale"] = panel["vol12"]
    panel["y_train"] = panel["target_xs"] / panel["scale"]
    return panel


COMMON = ["mkt1", "mkt12", "mkt_vol12", "usd1", "usd12"] + GEO_GLOBAL
SECTORS = GROUPS["Sector"]


def add_interactions(panel):
    """Sector x common-factor products, so that a linear model can let a
    common shock (oil-relevant geopolitics, the dollar) move sectors apart.
    Trees find these interactions on their own."""
    cols = []
    for f in COMMON:
        for s in SECTORS:
            name = f"{f}__x__{s}"
            panel[name] = panel[f] * panel[s]
            cols.append(name)
    return panel, cols
