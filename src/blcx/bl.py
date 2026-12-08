"""Black-Litterman machinery and the long-only portfolio optimiser."""
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from . import config as C


def shrunk_cov(returns):
    """Ledoit-Wolf shrinkage covariance of monthly simple returns."""
    X = returns.dropna(how="any").values
    return LedoitWolf().fit(X).covariance_


def inverse_vol_weights(cov):
    iv = 1.0 / np.sqrt(np.diag(cov))
    return iv / iv.sum()


def implied_returns(cov, w_ref, delta=C.RISK_AVERSION):
    """Reverse optimisation: the returns that make w_ref the optimal portfolio."""
    return delta * cov @ w_ref


def posterior(pi, cov, P, Q, Omega, tau=C.TAU):
    """Black-Litterman posterior mean and covariance (He and Litterman, 1999)."""
    tS = tau * cov
    A = P @ tS @ P.T + Omega
    K = tS @ P.T @ np.linalg.solve(A, np.eye(len(Q)))
    mu = pi + K @ (Q - P @ pi)
    M = tS - K @ P @ tS
    return mu, cov + M


def he_litterman_omega(cov, P, tau=C.TAU):
    return np.diag(np.diag(P @ (tau * cov) @ P.T))


def mean_variance(mu, cov, delta=C.RISK_AVERSION, w_max=C.W_MAX, w0=None):
    """max mu'w - delta/2 w'Cw  s.t. sum(w)=1, 0<=w<=w_max."""
    n = len(mu)
    w0 = np.full(n, 1.0 / n) if w0 is None else w0
    obj = lambda w: -(mu @ w - 0.5 * delta * w @ cov @ w)
    jac = lambda w: -(mu - delta * cov @ w)
    res = minimize(obj, w0, jac=jac, method="SLSQP",
                   bounds=[(0.0, w_max)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                 "jac": lambda w: np.ones(n)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0, w_max)
    return w / w.sum()
