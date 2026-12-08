"""Performance measures and statistical tests."""
import numpy as np
import pandas as pd
from scipy import stats


def nw_lags(T):
    return int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))


def nw_cov(X, lags=None):
    """Newey-West covariance of the sample mean components (Bartlett kernel)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    T = len(X)
    lags = nw_lags(T) if lags is None else lags
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    for l in range(1, lags + 1):
        G = Xc[l:].T @ Xc[:-l] / T
        S += (1 - l / (lags + 1)) * (G + G.T)
    return S


def nw_tstat(x):
    x = np.asarray(pd.Series(x).dropna(), float)
    se = np.sqrt(nw_cov(x)[0, 0] / len(x))
    return x.mean() / se


def sharpe_diff_test(r1, r2):
    """Ledoit and Wolf (2008) HAC test of equal Sharpe ratios (delta method)."""
    d = pd.concat([r1, r2], axis=1).dropna().values
    a, b = d[:, 0], d[:, 1]
    T = len(a)
    m1, m2, g1, g2 = a.mean(), b.mean(), (a ** 2).mean(), (b ** 2).mean()
    s1, s2 = np.sqrt(g1 - m1 ** 2), np.sqrt(g2 - m2 ** 2)
    diff = m1 / s1 - m2 / s2
    grad = np.array([g1 / s1 ** 3, -g2 / s2 ** 3, -0.5 * m1 / s1 ** 3, 0.5 * m2 / s2 ** 3])
    U = np.column_stack([a, b, a ** 2, b ** 2])
    se = np.sqrt(grad @ nw_cov(U) @ grad / T)
    z = diff / se
    return diff * np.sqrt(12), 2 * (1 - stats.norm.cdf(abs(z)))


def max_drawdown(r):
    w = (1 + r).cumprod()
    return float((w / w.cummax() - 1).min())


def perf(r, turnover=None):
    r = r.dropna()
    ann_m = r.mean() * 12
    ann_v = r.std() * np.sqrt(12)
    down = r[r < 0].std() * np.sqrt(12)
    mdd = max_drawdown(r)
    out = {
        "Ann. return": ann_m,
        "Ann. vol": ann_v,
        "Sharpe": ann_m / ann_v,
        "Sortino": ann_m / down,
        "Max DD": mdd,
        "Calmar": ann_m / abs(mdd),
        "Skew": r.skew(),
        "CVaR 5%": r[r <= r.quantile(0.05)].mean(),
    }
    if turnover is not None:
        out["Turnover"] = turnover.mean() * 12
    return out


def forecast_stats(df, bench_col=None):
    """Pooled out-of-sample accuracy of a set of forecasts.

    df has columns date, asset, target, pred (and bench_col if given).
    """
    y, p = df["target"], df["pred"]
    out = {"R2 vs zero (%)": 100 * (1 - ((y - p) ** 2).sum() / (y ** 2).sum())}
    # Clark-West against the zero forecast, averaged across assets each month
    cw = ((y ** 2) - ((y - p) ** 2 - p ** 2)).groupby(df["date"]).mean()
    out["CW t (zero)"] = nw_tstat(cw)
    if bench_col is not None:
        b = df[bench_col]
        out["R2 vs hist. mean (%)"] = 100 * (1 - ((y - p) ** 2).sum() / ((y - b) ** 2).sum())
        cwb = (((y - b) ** 2) - ((y - p) ** 2 - (b - p) ** 2)).groupby(df["date"]).mean()
        out["CW t (hist. mean)"] = nw_tstat(cwb)
    ic = df.groupby("date").apply(lambda g: stats.spearmanr(g["pred"], g["target"])[0],
                                  include_groups=False)
    out["Rank IC (mean)"] = ic.mean()
    out["Rank IC t"] = nw_tstat(ic)
    out["Hit rate (%)"] = 100 * (np.sign(y) == np.sign(p)).mean()
    return out, ic
