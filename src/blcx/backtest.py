"""Monthly rebalancing backtest of the competing allocation rules."""
import numpy as np
import pandas as pd

from . import config as C, bl


def omega_from_errors(fc, date, assets, window=C.OMEGA_WINDOW, cv=None):
    """Diagonal view uncertainty: each asset's mean squared forecast error over
    the last `window` months whose outcome is known at `date`. Before enough
    out-of-sample errors exist, the validation error of the latest refit is used."""
    past = fc[(fc["date"] < date) & (fc["date"] >= date - pd.offsets.MonthEnd(window))]
    mse = ((past["target_xs"] - past["pred"]) ** 2).groupby(past["asset"]).agg(["mean", "count"])
    out = []
    for a in assets:
        if a in mse.index and mse.loc[a, "count"] >= 12:
            out.append(mse.loc[a, "mean"])
        else:
            c = cv[(cv["asset"] == a) & (cv["refit"] <= date)].sort_values("refit")
            out.append(c["cv_mse"].iloc[-1])
    return np.diag(out)


class Backtest:
    def __init__(self, R, forecasts, cv_mse, start, end):
        self.R = R                    # simple monthly returns, stamped at month end
        self.fc = forecasts
        self.cv = cv_mse
        self.dates = [d for d in R.index if start <= d <= end]

    def _cov(self, t):
        win = self.R.loc[:t].tail(C.COV_WINDOW).dropna(axis=0, how="any")
        return bl.shrunk_cov(win)

    def views(self, model, t, assets):
        f = self.fc[(self.fc["model"] == model) & (self.fc["date"] == t)].set_index("asset")
        return f.loc[assets, "pred"].values

    def run(self, rule, **kw):
        assets = list(self.R.columns)
        W, prev = {}, None
        for t in self.dates:
            S = self._cov(t)
            w = rule(self, t, assets, S, prev, **kw)
            W[t] = w
            prev = w
        W = pd.DataFrame(W, index=assets).T
        return self.evaluate(W)

    def evaluate(self, W, cost_bps=C.COST_BPS):
        """Gross and net returns. Weights chosen at t earn the t+1 return."""
        R_next = self.R.shift(-1).loc[W.index]
        gross = (W * R_next).sum(axis=1)
        # weights drift with returns before the next rebalance
        drift = W * (1 + R_next)
        drift = drift.div(drift.sum(axis=1), axis=0).shift(1)
        turnover = (W - drift).abs().sum(axis=1)
        turnover.iloc[0] = W.iloc[0].abs().sum()
        net = gross - cost_bps / 1e4 * turnover
        idx = R_next.index + pd.offsets.MonthEnd(1)   # stamp at the month the return is earned
        return {"weights": W, "gross": pd.Series(gross.values, idx),
                "net": pd.Series(net.values, idx), "turnover": pd.Series(turnover.values, idx)}


# ---------------------------------------------------------------------------
# Allocation rules. Each returns a weight vector for formation date t.
# ---------------------------------------------------------------------------
def rule_equal(bt, t, assets, S, prev):
    return np.full(len(assets), 1.0 / len(assets))


def rule_inverse_vol(bt, t, assets, S, prev):
    return bl.inverse_vol_weights(S)


def rule_mv_hist(bt, t, assets, S, prev):
    mu = bt.R.loc[:t].tail(C.COV_WINDOW).mean().values
    return bl.mean_variance(mu, S, w0=prev)


def rule_mv_model(bt, t, assets, S, prev, model):
    return bl.mean_variance(bt.views(model, t, assets), S, w0=prev)


def rule_bl(bt, t, assets, S, prev, model, omega="errors", omega_scale=1.0,
            tau=C.TAU, delta=C.RISK_AVERSION, prior="inverse_vol"):
    w_ref = bl.inverse_vol_weights(S) if prior == "inverse_vol" else np.full(len(assets), 1 / len(assets))
    pi = bl.implied_returns(S, w_ref, delta)
    P = np.eye(len(assets))
    rel = bt.views(model, t, assets)
    # The model forecasts relative returns; their level is set by equilibrium.
    Q = pi.mean() + (rel - rel.mean())
    fc = bt.fc[bt.fc["model"] == model]
    cv = bt.cv[bt.cv["model"] == model]
    if omega == "errors":
        Om = omega_from_errors(fc, t, assets, cv=cv)
    else:
        Om = bl.he_litterman_omega(S, P, tau)
    mu, S_post = bl.posterior(pi, S, P, Q, omega_scale * Om, tau)
    return bl.mean_variance(mu, S_post, delta=delta, w0=prev)
