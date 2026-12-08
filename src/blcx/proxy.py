"""Free proxies for metal futures after the futures archive ends (April 2023).

Sources (pinned copies in data/external):
  westmetall_monthend_2008_2026.csv  Last daily observation of each month from
      westmetall.com: LME official cash-settlement and 3-month prices for
      copper, aluminium, lead, nickel, tin and zinc; London gold fixing (USD/oz);
      fine silver (EUR/kg) and the ECB euro reference rate (USD per EUR).
  TB3MS.csv  3-month Treasury bill rate, monthly (FRED).

Construction
  LME metals. The archive holds Bloomberg-style monthly prompts. With only cash
  (C) and 3-month (F3) prices, the k-month forward is interpolated log-linearly,
  ln F_k = ln C + (k/3)(ln F3 - ln C), and the two positions of the main study
  are mimicked: the main position holds the 2-month forward for a month (it is
  then a 1-month forward), the second position holds the 3-month forward.
  Carry is the annualised cash-to-3-month slope, 4 (ln C - ln F3).
  Gold and silver. Futures on non-perishable metals with negligible lease rates
  earn the spot return minus the financing rate, so the excess return is
  Delta ln S - rf/12 and carry is -rf.
"""
import numpy as np
import pandas as pd

from . import config as C

LME = {"Cu": "Copper", "Al": "Aluminum", "Pb": "Lead", "Ni": "Nickel", "Sn": "Tin", "Zn": "Zinc"}
METALS = ["Gold", "Silver", "Aluminum", "Copper", "Lead", "Nickel", "Tin", "Zinc"]
WM_FILE = C.ROOT / "data" / "external" / "westmetall_monthend_2008_2026.csv"
TB_FILE = C.ROOT / "data" / "external" / "TB3MS.csv"
PROXY_END = "2026-11-30"          # last complete month in the snapshot


def _load_wm():
    w = pd.read_csv(WM_FILE)
    w["date"] = pd.to_datetime(dict(year=w.year, month=w.month, day=1)) + pd.offsets.MonthEnd(0)
    w = w[w["date"] <= PROXY_END]
    v1 = w.pivot(index="date", columns="series", values="value1")
    v2 = w.pivot(index="date", columns="series", values="value2")
    return v1, v2


def load_rf():
    t = pd.read_csv(TB_FILE)
    t["date"] = pd.to_datetime(t["observation_date"]) + pd.offsets.MonthEnd(0)
    return t.set_index("date")["TB3MS"].astype(float) / 100.0


def build_proxy():
    """Monthly log returns (main and second position), carry and a front-price
    proxy for the eight metals, January 2008 to November 2026."""
    v1, v2 = _load_wm()
    idx = pd.date_range(v1.index.min(), PROXY_END, freq="ME")
    v1, v2 = v1.reindex(idx), v2.reindex(idx)
    rf = load_rf().reindex(idx)
    ret, ret3, carry, front = {}, {}, {}, {}
    for code, name in LME.items():
        lc, l3 = np.log(v1[code]), np.log(v2[code])
        lf = {k: lc + k / 3.0 * (l3 - lc) for k in (1, 2, 3)}
        ret[name] = lf[1] - lf[2].shift(1)
        ret3[name] = lf[2] - lf[3].shift(1)
        carry[name] = 4.0 * (lc - l3)
        front[name] = np.exp(lf[1])
    spot = {"Gold": v1["AuUSD"], "Silver": v1["AgEUR"] * v1["EURUSD"]}
    for name, s in spot.items():
        r = np.log(s).diff() - rf.shift(1) / 12.0
        ret[name], ret3[name] = r, r
        carry[name] = -rf
        front[name] = s
    out = [pd.DataFrame(d)[METALS] for d in (ret, ret3, carry, front)]
    return out


# ---------------------------------------------------------------------------
# Energy and grains: front-month continuous futures (Yahoo Finance)
# ---------------------------------------------------------------------------
# Source (pinned copy, not redistributed): data/external/yahoo_front_month_daily.csv,
# daily settlement of the front-month continuous contracts CL=F, HO=F, NG=F, ZC=F,
# ZW=F, ZS=F and PL=F, rebuilt with scripts/extract_yahoo.js.
#
# Construction. The continuous series holds the first nearby contract and switches
# to the next one the trading day after the front contract's last trading day,
# which is taken from the exchange rules (CL: three business days before the 25th
# of the month before delivery; HO: last business day of that month; NG: three
# business days before the first day of the delivery month; corn, wheat and
# soybeans: business day before the 15th of the delivery month; platinum: third-last
# business day of the delivery month).
#   Return. The monthly return is the sum of daily log changes with the change on
#   each switch day removed (a rolled front-month position).
#   Carry. The change on a switch day is, up to one day of price movement, the log
#   spread between the two contracts, so carry is minus that change, annualised by
#   the number of months between the contracts, carried forward to month end. For
#   platinum the switch-day spread is too small to be measured this way, so carry
#   is minus the Treasury bill rate, as for gold and silver.
# Both raw proxies are then calibrated on the overlap with the futures archive
# (January 2001 to April 2023, i.e. before any post-sample month): the mean return
# gap is removed and carry is mapped to the archive scale by OLS. The calibration
# uses no data after April 2023.
YAHOO_FILE = C.ROOT / "data" / "external" / "yahoo_front_month_daily.csv"
EG = {"WTI": "CL=F", "HeatingOil": "HO=F", "NatGas": "NG=F",
      "Corn": "ZC=F", "Wheat": "ZW=F", "Soybeans": "ZS=F", "Platinum": "PL=F"}
GRAIN_MONTHS = {"Corn": [3, 5, 7, 9, 12], "Wheat": [3, 5, 7, 9, 12],
                "Soybeans": [1, 3, 5, 7, 8, 9, 11]}
CAL = ("2001-01-31", "2023-04-30")
CAL_START = {"Platinum": "2010-01-31"}   # Yahoo platinum has gaps before 2010
ALL_PROXY = METALS + list(EG)


def _load_yahoo():
    y = pd.read_csv(YAHOO_FILE, parse_dates=["date"])
    return y.pivot(index="date", columns="symbol", values="close")


def _switch_days(name, td):
    """Trading days on which the continuous series moves to the next contract."""
    td = pd.DatetimeIndex(td)
    out = []
    for M in pd.period_range(td[0].to_period("M") + 1, td[-1].to_period("M") + 2, freq="M"):
        prev = M - 1
        in_prev = td[(td.year == prev.year) & (td.month == prev.month)]
        if name == "WTI":
            c = td[td <= pd.Timestamp(prev.year, prev.month, 25)]
            if len(c) < 4:
                continue
            last = td[td.get_loc(c[-1]) - 3]
        elif name == "HeatingOil":
            if len(in_prev) == 0:
                continue
            last = in_prev[-1]
        elif name == "Platinum":
            if M.month not in (1, 4, 7, 10):
                continue
            in_m = td[(td.year == M.year) & (td.month == M.month)]
            if len(in_m) < 3:
                continue
            last = in_m[-3]
        elif name == "NatGas":
            if len(in_prev) < 3:
                continue
            last = in_prev[-3]
        else:
            if M.month not in GRAIN_MONTHS[name]:
                continue
            c = td[td < pd.Timestamp(M.year, M.month, 15)]
            if len(c) == 0:
                continue
            last = c[-1]
        i = td.get_loc(last) + 1
        if i < len(td):
            out.append((td[i], M.month))
    return out


def _months_to_next(name, m):
    if name == "Platinum":
        return 3
    if name not in GRAIN_MONTHS:
        return 1
    cm = GRAIN_MONTHS[name]
    nxt = [x for x in cm if x > m]
    return (nxt[0] - m) if nxt else (cm[0] + 12 - m)


def build_proxy_eg_raw():
    """Raw monthly return, carry and front price for energy and grains."""
    y = _load_yahoo()
    ret, carry, front = {}, {}, {}
    for name, sym in EG.items():
        s = y[sym].dropna()
        if name in GRAIN_MONTHS:          # Yahoo quotes grains in cents per bushel
            s = s / 100.0
        lr = np.log(s).diff()
        sw = _switch_days(name, s.index)
        days = pd.DatetimeIndex([d for d, _ in sw])
        jump = lr.reindex(days)
        adj = lr.copy()
        adj.loc[adj.index.isin(days)] = 0.0
        ret[name] = adj.resample("ME").sum(min_count=1)
        k = np.array([_months_to_next(name, d.month) for d in days], dtype=float)
        c = pd.Series(-jump.values * 12.0 / k, index=days)
        months = pd.date_range(s.index[0], s.index[-1], freq="ME")
        carry[name] = c.resample("ME").last().reindex(months).ffill()
        if name == "Platinum":
            carry[name] = -load_rf()
        front[name] = s.resample("ME").last()
    end = pd.Timestamp(PROXY_END)
    out = [pd.DataFrame(d).loc[:end, list(EG)] for d in (ret, carry, front)]
    return out


def calibrate_eg(raw_ret, raw_carry, arch_ret, arch_carry):
    """Remove the mean return gap and map carry to the archive scale (OLS),
    both estimated on the overlap CAL only."""
    ret, carry, params = raw_ret.copy(), raw_carry.copy(), {}
    for n in EG:
        lo = CAL_START.get(n, CAL[0])
        jr = pd.concat([arch_ret[n], raw_ret[n]], axis=1, keys=["a", "p"]).loc[lo:CAL[1]].dropna()
        jc = pd.concat([arch_carry[n], raw_carry[n]], axis=1, keys=["a", "p"]).loc[lo:CAL[1]].dropna()
        gap = (jr["p"] - jr["a"]).mean()
        b, a = (1.0, 0.0) if n == "Platinum" else np.polyfit(jc["p"], jc["a"], 1)
        ret[n] = raw_ret[n] - gap
        carry[n] = a + b * raw_carry[n]
        params[n] = {"ret_gap": gap, "carry_a": a, "carry_b": b}
    return ret, carry, params
