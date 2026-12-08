"""Step 1: build the monthly panel and check the futures returns against spot.

For every commodity we compare the monthly futures return with the change in
the end-of-month spot price. If contracts are matched correctly across months,
the two series move almost one-for-one, and the average gap between them is
close to the average carry (the roll yield that futures earn and spot does not).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from blcx import config as C, data

SPOT_NAME = {"WTI": "wti", "HeatingOil": "heatoil", "NatGas": "henryhub", "Gold": "gold",
             "Silver": "silver", "Platinum": "platinum", "Aluminum": "aluminum",
             "Copper": "copper", "Lead": "lead", "Nickel": "nickel", "Tin": "tin",
             "Zinc": "zinc", "Corn": "corn", "Wheat": "wheat", "Soybeans": "soybeans"}


def main():
    ret, _ret3, carry, _front, gpr, usd = data.build_all()
    spot = data.load_spot_eom()
    rows = []
    for c in ret.columns:
        s = np.log(spot[SPOT_NAME[c]]).diff().rename("spot")
        j = pd.concat([ret[c].rename("fut"), s, carry[c].shift(1).rename("carry")],
                      axis=1, sort=True).dropna()
        rows.append({
            "Commodity": c,
            "Sector": C.UNIVERSE[c][2],
            "First return": ret[c].first_valid_index().strftime("%Y-%m"),
            "Mean (ann.)": ret[c].mean() * 12,
            "Vol (ann.)": ret[c].std() * np.sqrt(12),
            "Corr. with spot": j["fut"].corr(j["spot"]),
            "Futures minus spot (ann.)": (j["fut"] - j["spot"]).mean() * 12,
            "Mean carry (ann.)": j["carry"].mean(),
        })
    tab = pd.DataFrame(rows).set_index("Commodity")
    C.TABLES.mkdir(parents=True, exist_ok=True)
    tab.to_csv(C.TABLES / "data_validation.csv", float_format="%.4f")
    print(tab.round(3).to_string())
    print(f"\nGPR: {gpr.index.min():%Y-%m} to {gpr.index.max():%Y-%m}; "
          f"USD index: {usd.index.min():%Y-%m} to {usd.index.max():%Y-%m}")


if __name__ == "__main__":
    main()
