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
