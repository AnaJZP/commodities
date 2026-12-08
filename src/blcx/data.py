"""Builds the monthly panel of commodity futures returns, curve signals,
the dollar factor and the geopolitical risk series from the raw files."""
import re
import numpy as np
import pandas as pd

from . import config as C

FUT_DIR = C.RAW / "futures_unzipped" / "Futures Data"
SPOT_FILE = C.RAW / "futures_unzipped" / "Spot Package" / "AllSpotDataM.xlsx"
# Official GPR file (Caldara and Iacoviello), snapshot downloaded on 2026-12-08
# from https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls
# (last modified 2026-12-07, data through November 2026). The file is updated
# every month and past values are occasionally revised, so the study uses
# this pinned copy. scripts/00_fetch_data.sh can refresh it.
GPR_FILE = C.ROOT / "data" / "external" / "data_gpr_export.xls"
FX_FILE = C.RAW / "fx" / "data" / "monthly.csv"


# ---------------------------------------------------------------------------
# Futures curves
# ---------------------------------------------------------------------------
def load_curve(stem: str, root: str) -> pd.DataFrame:
    """End-of-month settlement prices, one column per nearby contract.

    The archive lists contracts by nearby number (root1 = front contract).
    Rows are month ends; the partial May-2023 row is dropped.
    """
    raw = pd.read_excel(FUT_DIR / f"{stem}.xlsx", sheet_name="Last_day_month")
    avg = pd.read_excel(FUT_DIR / f"{stem}.xlsx", sheet_name="Monthly_Average")
    if {"month", "year"}.issubset(avg.columns):
        dates = pd.to_datetime(dict(year=avg["year"], month=avg["month"], day=1))
    else:  # gold: no calendar columns; the file is aligned with WTI (Jan-1990 start)
        dates = pd.date_range("1990-01-01", periods=len(avg), freq="MS")
    dates = dates + pd.offsets.MonthEnd(0)
    pat = re.compile(rf"^{root}(\d+)$")
    cols = {int(pat.match(c).group(1)): c for c in raw.columns if isinstance(c, str) and pat.match(c)}
    curve = pd.DataFrame({n: pd.to_numeric(raw[cols[n]], errors="coerce").values
                          for n in sorted(cols)}, index=pd.DatetimeIndex(dates, name="date"))
    curve = curve[curve.index <= C.DATA_END]
    curve = curve.where(curve > 0)
    return curve


def rolls_next_month(rule, dates: pd.DatetimeIndex) -> np.ndarray:
    """True when the front contract expires during month t+1, so that the
    nearby number of every contract falls by one between t and t+1."""
    if rule == "monthly":
        return np.ones(len(dates), dtype=bool)
    nxt = (dates + pd.offsets.MonthEnd(1)).month
    return np.isin(nxt, rule)


def spacing_months(rule, dates: pd.DatetimeIndex) -> np.ndarray:
    """Months between the delivery dates of the first and second nearby."""
    if rule == "monthly":
        return np.ones(len(dates))
    listing = sorted(rule)
    out = []
    for m in dates.month:
        later = [x for x in listing if x > m]
        first = later[0] if later else listing[0] + 12
        rest = [x for x in listing + [x + 12 for x in listing] if x > first]
        out.append(rest[0] - first)
    return np.asarray(out, dtype=float)


def position_return(curve: pd.DataFrame, rolls: np.ndarray, n: int) -> pd.Series:
    """Log return from t to t+1 of the contract that is the n-th nearby at t.

    The return is stamped at t+1 (the month in which it is earned).
    """
    nxt_idx = np.where(rolls, n - 1, n)
    fwd = np.array([curve[k].shift(-1).iloc[i] if k in curve else np.nan
                    for i, k in enumerate(nxt_idx)])
    r = np.log(fwd / curve[n].values)
    return pd.Series(r, index=curve.index).shift(1)


def build_futures_panel():
    rets, rets3, carry, front = {}, {}, {}, {}
    for name, (stem, root, _sector, rule) in C.UNIVERSE.items():
        cv = load_curve(stem, root)
        rl = rolls_next_month(rule, cv.index)
        rets[name] = position_return(cv, rl, 2)    # main investable position
        rets3[name] = position_return(cv, rl, 3)   # one contract further out
        sp = spacing_months(rule, cv.index)
        carry[name] = np.log(cv[1] / cv[2]) * 12.0 / sp
        front[name] = cv[1]
    ret = pd.DataFrame(rets)
    ret3 = pd.DataFrame(rets3)
    carry = pd.DataFrame(carry)
    front = pd.DataFrame(front)
    return ret, ret3, carry, front


# ---------------------------------------------------------------------------
# Spot prices (only used to validate the futures returns)
# ---------------------------------------------------------------------------
def load_spot_eom() -> pd.DataFrame:
    x = pd.read_excel(SPOT_FILE, sheet_name="All")
    dates = pd.to_datetime(x["date"]) + pd.offsets.MonthEnd(0)
    keep = {c[:-4]: x[c].values for c in x.columns if str(c).endswith("_eom")}
    return pd.DataFrame(keep, index=pd.DatetimeIndex(dates, name="date"))


# ---------------------------------------------------------------------------
# Geopolitical risk (Caldara and Iacoviello, 2022)
# ---------------------------------------------------------------------------
def load_gpr() -> pd.DataFrame:
    g = pd.read_excel(GPR_FILE).copy()
    g = g[g["month"].notna()]
    g["date"] = pd.to_datetime(g["month"]) + pd.offsets.MonthEnd(0)
    g = g.set_index("date")
    out = g[["GPR", "GPRT", "GPRA"]].astype(float)
    # Commodity-specific index: average country GPR share across producers
    for c, countries in C.PRODUCERS.items():
        out[f"CGPR_{c}"] = g[[f"GPRC_{k}" for k in countries]].astype(float).mean(axis=1)
    return out.dropna()


# ---------------------------------------------------------------------------
# Dollar factor: geometric index with the ICE DXY weights, from Federal
# Reserve H.10 monthly averages (all series quoted as foreign currency per USD).
# Before 1999 the euro leg uses the Deutsche mark at the fixed conversion rate.
# ---------------------------------------------------------------------------
DXY_WEIGHTS = {"Euro": 0.576, "Japan": 0.136, "United Kingdom": 0.119,
               "Canada": 0.091, "Sweden": 0.042, "Switzerland": 0.036}


def load_dollar() -> pd.Series:
    fx = pd.read_csv(FX_FILE, parse_dates=["Date"])
    fx = fx.pivot_table(index="Date", columns="Country", values="Exchange rate")
    fx.index = fx.index + pd.offsets.MonthEnd(0)
    eur = fx["Euro"].copy()
    pre = eur.isna() & fx["Germany"].notna()
    eur[pre] = fx.loc[pre, "Germany"] / 1.95583
    fx["Euro"] = eur
    logidx = sum(w * np.log(fx[c]) for c, w in DXY_WEIGHTS.items())
    return np.exp(logidx).rename("USD").dropna()


def build_all():
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    ret, ret3, carry, front = build_futures_panel()
    gpr = load_gpr()
    usd = load_dollar()
    ret.to_csv(C.PROCESSED / "returns_log.csv")
    ret3.to_csv(C.PROCESSED / "returns3_log.csv")
    carry.to_csv(C.PROCESSED / "carry.csv")
    front.to_csv(C.PROCESSED / "front_price.csv")
    gpr.to_csv(C.PROCESSED / "gpr.csv")
    usd.to_csv(C.PROCESSED / "usd.csv")
    return ret, ret3, carry, front, gpr, usd
