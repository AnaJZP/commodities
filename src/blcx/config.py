"""Central configuration for the BL-XGBoost commodity study.

Every number that shapes the results lives here, so that a reader can see
the full design in one place and change it without touching the code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SEED = 20261208

# ---------------------------------------------------------------------------
# Universe: 15 commodity futures with a continuous history from mid-1997.
# Gasoline (RBOB, from 2005) and ethanol (from 2005, thin market) are excluded
# so that the investable cross-section is the same over the whole test period.
# ---------------------------------------------------------------------------
# file stem, ticker root, sector, roll rule
# roll rule "monthly": the n-th nearby at t becomes the (n-1)-th nearby at t+1
# roll rule = tuple of months: the front contract expires during these
# calendar months, so the shift n -> n-1 only happens when t+1 is one of them.
# The archive follows the Bloomberg generic convention: energy and LME metals
# list every month, while COMEX/NYMEX precious metals and CBOT grains only use
# their active delivery months. The calendars below were checked against the
# data (scripts/01_build_data.py prints the diagnostics).
UNIVERSE = {
    "WTI":       ("wtifuturesdata",      "CL", "Energy",     "monthly"),
    "HeatingOil": ("heatoilfuturesdata", "HO", "Energy",     "monthly"),
    "NatGas":    ("henryhubfuturesdata", "NG", "Energy",     "monthly"),
    "Gold":      ("goldfuturesdata",     "GC", "Precious",   (2, 4, 6, 8, 10, 12)),
    "Silver":    ("silverfuturesdata",   "SI", "Precious",   (3, 5, 7, 9, 12)),
    "Platinum":  ("platinumfuturesdata", "PL", "Precious",   (1, 4, 7, 10)),
    "Aluminum":  ("aluminumfuturesdata", "LA", "Industrial", "monthly"),
    "Copper":    ("copperfuturesdata",   "LP", "Industrial", "monthly"),
    "Lead":      ("leadfuturesdata",     "LL", "Industrial", "monthly"),
    "Nickel":    ("nickelfuturesdata",   "LN", "Industrial", "monthly"),
    "Tin":       ("tinfuturesdata",      "LT", "Industrial", "monthly"),
    "Zinc":      ("zincfuturesdata",     "LX", "Industrial", "monthly"),
    "Corn":      ("cornfuturesdata",     "C",  "Agriculture", (3, 5, 7, 9, 12)),
    "Wheat":     ("wheatfuturesdata",    "W",  "Agriculture", (3, 5, 7, 9, 12)),
    "Soybeans":  ("soybeansfuturesdata", "S",  "Agriculture", (1, 3, 5, 7, 8, 9, 11)),
}

# Main producing / exporting countries used to build a commodity-specific
# geopolitical risk index from the country-level GPR series. The lists keep
# the largest producers or exporters among the 44 countries that Caldara and
# Iacoviello cover (sources: USGS Mineral Commodity Summaries 2023, EIA
# International Energy Statistics, USDA FAS PSD). The lists are fixed for the
# whole sample and were set before looking at any return data.
PRODUCERS = {
    "WTI":        ["SAU", "RUS", "USA", "CAN", "VEN"],
    "HeatingOil": ["SAU", "RUS", "USA", "CAN", "VEN"],
    "NatGas":     ["USA", "CAN", "RUS"],
    "Gold":       ["CHN", "AUS", "RUS", "CAN", "USA", "ZAF"],
    "Silver":     ["MEX", "CHN", "PER", "RUS", "POL", "CHL"],
    "Platinum":   ["ZAF", "RUS"],
    "Aluminum":   ["CHN", "RUS", "IND", "CAN"],
    "Copper":     ["CHL", "PER", "CHN", "USA"],
    "Lead":       ["CHN", "AUS", "PER", "USA", "MEX"],
    "Nickel":     ["IDN", "PHL", "RUS", "CAN", "AUS"],
    "Tin":        ["CHN", "IDN", "PER", "BRA", "MYS"],
    "Zinc":       ["CHN", "PER", "AUS", "IND", "USA", "MEX"],
    "Corn":       ["USA", "BRA", "ARG", "UKR"],
    "Wheat":      ["RUS", "USA", "CAN", "AUS", "UKR", "ARG"],
    "Soybeans":   ["BRA", "USA", "ARG"],
}

# Last complete month in the futures archive (the May-2023 row is partial).
DATA_END = "2023-04-30"

# ---------------------------------------------------------------------------
# Forecasting design
# ---------------------------------------------------------------------------
OOS_START = "2003-01-31"      # first month whose return is forecast out of sample
REFIT_EVERY = 12              # months between model refits (annual)
CV_FOLDS = 3                  # expanding-window validation folds inside each refit
CV_FOLD_MONTHS = 24           # length of each validation block

XGB_GRID = {
    "max_depth": [1, 2, 3],
    "n_estimators": [100, 300],
    "learning_rate": [0.01, 0.03],
    "min_child_weight": [50, 150],
    "reg_lambda": [10.0, 50.0],
}
XGB_FIXED = dict(subsample=0.7, colsample_bytree=0.7, objective="reg:squarederror",
                 tree_method="hist", n_jobs=2)
RIDGE_ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5]

# ---------------------------------------------------------------------------
# Portfolio design
# ---------------------------------------------------------------------------
COV_WINDOW = 60               # months of returns for the covariance matrix
COV_MIN = 36
RISK_AVERSION = 2.5           # delta in the reverse-optimisation step
TAU = 0.05                    # scales the uncertainty of the prior
OMEGA_WINDOW = 36             # months of out-of-sample errors used to build Omega
W_MAX = 0.25                  # cap per commodity (long-only, fully invested)
COST_BPS = 5                  # one-way trading cost per unit of turnover
