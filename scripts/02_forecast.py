"""Step 2: walk-forward forecasts for every view-generating model.

Models
  xgb_full   XGBoost with all predictors (main specification)
  xgb_nogpr  XGBoost without any geopolitical predictor
  xgb_globalgpr XGBoost with the global GPR index but no producer-country GPR
  ridge_full Ridge regression with all predictors plus sector interactions
             (linear benchmark)
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from blcx import config as C, features as F, models as M


def load_panel():
    P = C.PROCESSED
    rd = lambda f: pd.read_csv(P / f, index_col=0, parse_dates=True)
    panel = F.build_panel(rd("returns_log.csv"), rd("returns3_log.csv"), rd("carry.csv"),
                          rd("front_price.csv"), rd("gpr.csv"), rd("usd.csv")["USD"])
    panel.to_csv(P / "panel.csv", index=False, float_format="%.8g")
    return panel


def main():
    np.random.seed(C.SEED)
    panel = load_panel()
    print(f"Panel: {len(panel)} rows, {panel['date'].min():%Y-%m} to {panel['date'].max():%Y-%m}")
    panel, inter = F.add_interactions(panel)
    no_geo = [f for f in F.ALL_FEATURES if f not in F.GEO]
    global_only = [f for f in F.ALL_FEATURES if f not in F.GEO_PROD]
    runs = [("xgb_full", M.XGBModel, F.ALL_FEATURES, True),
            ("xgb_nogpr", M.XGBModel, no_geo, False),
            ("xgb_globalgpr", M.XGBModel, global_only, False),
            ("ridge_full", M.RidgeModel, F.ALL_FEATURES + inter, False)]
    preds, cvs, pars = [], [], []
    for label, cls, feats, sh in runs:
        t0 = time.time()
        out = M.walk_forward(panel, cls, feats, with_shap=sh, label=label)
        preds.append(out[0]); cvs.append(out[1]); pars.append(out[2])
        if sh:
            out[3].to_csv(C.PROCESSED / "shap_oos.csv", index=False)
        print(f"{label} done in {time.time() - t0:.0f}s")
    pd.concat(preds).to_csv(C.PROCESSED / "forecasts.csv", index=False)
    pd.concat(cvs).to_csv(C.PROCESSED / "cv_mse.csv", index=False)
    pd.concat(pars).to_csv(C.TABLES / "hyperparameters.csv", index=False)


if __name__ == "__main__":
    main()
