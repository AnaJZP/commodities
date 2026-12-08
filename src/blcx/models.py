"""Walk-forward forecasting with XGBoost and ridge regression.

At each annual refit date T the model only sees rows whose target was already
realised at T. Hyperparameters are chosen by expanding-window validation
inside that training sample; the selected model then forecasts the next
twelve months. Nothing from the test period leaks into training.
"""
import itertools
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from . import config as C


def refit_dates(dates):
    start = pd.Timestamp(C.OOS_START) - pd.offsets.MonthEnd(1)  # first formation date
    months = sorted(d for d in dates.unique() if d >= start)
    return months[::C.REFIT_EVERY]


def _winsor(y, lo, hi):
    return y.clip(lo, hi)


def _cv_splits(train):
    """Expanding-window validation blocks at the end of the training sample."""
    months = np.array(sorted(train["date"].unique()))
    out = []
    for k in range(C.CV_FOLDS, 0, -1):
        end = len(months) - (k - 1) * C.CV_FOLD_MONTHS
        beg = end - C.CV_FOLD_MONTHS
        if beg < 60:
            continue
        tr = train["date"] < months[beg]
        va = train["date"].isin(months[beg:end])
        out.append((tr.values, va.values))
    return out


class XGBModel:
    name = "xgb"

    def __init__(self, features):
        self.features = features

    def _fit(self, X, y, params):
        m = xgb.XGBRegressor(**params, **C.XGB_FIXED, random_state=C.SEED)
        m.fit(X, y)
        return m

    def tune_and_fit(self, train):
        X, y = train[self.features], train["y_train"]
        grid = [dict(zip(C.XGB_GRID, v)) for v in itertools.product(*C.XGB_GRID.values())]
        splits = _cv_splits(train)
        best, best_score, best_err = None, np.inf, None
        for p in grid:
            errs, raw = [], []
            for tr, va in splits:
                lo, hi = y[tr].quantile([0.01, 0.99])
                m = self._fit(X[tr], _winsor(y[tr], lo, hi), p)
                yhat = m.predict(X[va])
                errs.append(pd.Series(y[va].values - yhat, index=train.index[va]))
                raw.append(pd.Series(train["target_xs"][va].values - yhat * train["scale"][va].values,
                                     index=train.index[va]))
            score = float((pd.concat(errs) ** 2).mean())
            if score < best_score:
                best, best_score, best_err = p, score, pd.concat(raw)
        lo, hi = y.quantile([0.01, 0.99])
        self.model = self._fit(X, _winsor(y, lo, hi), best)
        self.params = best
        self.cv_mse_by_asset = (best_err ** 2).groupby(train.loc[best_err.index, "asset"]).mean()
        return self

    def predict(self, df):
        return self.model.predict(df[self.features])

    def shap_values(self, df):
        ex = shap.TreeExplainer(self.model)
        return ex.shap_values(df[self.features])


class RidgeModel:
    name = "ridge"

    def __init__(self, features):
        self.features = features

    def _prep(self, X, fit=False):
        if fit:
            self.med = X.median()
        X = X.fillna(self.med).fillna(0.0)
        if fit:
            self.scaler = StandardScaler().fit(X)
        return self.scaler.transform(X)

    def tune_and_fit(self, train):
        X, y = train[self.features], train["y_train"]
        splits = _cv_splits(train)
        best, best_score, best_err = None, np.inf, None
        for a in C.RIDGE_ALPHAS:
            errs, raw = [], []
            for tr, va in splits:
                lo, hi = y[tr].quantile([0.01, 0.99])
                Xt = self._prep(X[tr], fit=True)
                m = Ridge(alpha=a).fit(Xt, _winsor(y[tr], lo, hi))
                yhat = m.predict(self._prep(X[va]))
                errs.append(pd.Series(y[va].values - yhat, index=train.index[va]))
                raw.append(pd.Series(train["target_xs"][va].values - yhat * train["scale"][va].values,
                                     index=train.index[va]))
            score = float((pd.concat(errs) ** 2).mean())
            if score < best_score:
                best, best_score, best_err = a, score, pd.concat(raw)
        lo, hi = y.quantile([0.01, 0.99])
        self.model = Ridge(alpha=best).fit(self._prep(X, fit=True), _winsor(y, lo, hi))
        self.params = {"alpha": best}
        self.cv_mse_by_asset = (best_err ** 2).groupby(train.loc[best_err.index, "asset"]).mean()
        return self

    def predict(self, df):
        return self.model.predict(self._prep(df[self.features]))


def walk_forward(panel, model_cls, features, with_shap=False, label=None, log=print):
    """Returns out-of-sample forecasts, CV error variances and (optionally) SHAP."""
    label = label or model_cls.name
    dates = refit_dates(panel["date"])
    preds, cvmse, params, shaps = [], [], [], []
    for i, T in enumerate(dates):
        nxt = dates[i + 1] if i + 1 < len(dates) else panel["date"].max() + pd.offsets.MonthEnd(1)
        train = panel[(panel["date"] < T) & panel["y_train"].notna()]
        test = panel[(panel["date"] >= T) & (panel["date"] < nxt)]
        if test.empty:
            continue
        m = model_cls(features).tune_and_fit(train)
        p = test[["date", "asset", "target", "target_xs"]].copy()
        p["pred"] = m.predict(test) * test["scale"].values   # relative return forecast
        p["model"] = label
        preds.append(p)
        cv = m.cv_mse_by_asset.rename("cv_mse").reset_index()
        cv["refit"] = T
        cv["model"] = label
        cvmse.append(cv)
        params.append({"model": label, "refit": T, "n_train": len(train), **m.params})
        if with_shap:
            # SHAP values are on the volatility-scaled target
            sv = pd.DataFrame(m.shap_values(test), columns=features, index=test.index)
            sv[["date", "asset", "sector"]] = test[["date", "asset", "sector"]]
            shaps.append(sv)
        log(f"  [{label}] refit {T:%Y-%m}: n_train={len(train)}, params={m.params}")
    out = (pd.concat(preds), pd.concat(cvmse), pd.DataFrame(params))
    if with_shap:
        out = out + (pd.concat(shaps),)
    return out
