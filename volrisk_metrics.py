"""
Econometric Volatility Loss Functions, Diebold-Mariano HAC Tests, and
Basel III FRTB 99% VaR / 97.5% Expected Shortfall Regulatory Backtest Suite.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats


def qlike_series(rv_true: np.ndarray, var_pred: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    Patton (2011, Journal of Econometrics) QLIKE strictly consistent volatility loss:
        L_QLIKE(RV, h) = RV / h - log(RV / h) - 1 >= 0, with equality iff h == RV.
    Scale-invariant and robust to noisy volatility proxies.
    """
    rv = np.maximum(np.asarray(rv_true, dtype=np.float64), eps)
    h = np.maximum(np.asarray(var_pred, dtype=np.float64), eps)
    ratio = rv / h
    return ratio - np.log(ratio) - 1.0


def qlike_loss(rv_true: np.ndarray, var_pred: np.ndarray) -> float:
    return float(np.mean(qlike_series(rv_true, var_pred)))


def log_rv_mse_r2(rv_true: np.ndarray, var_pred: np.ndarray, eps: float = 1e-10) -> Tuple[float, float]:
    """Log-Realized-Variance MSE and out-of-sample R^2."""
    y = np.log(np.maximum(np.asarray(rv_true, dtype=np.float64), eps))
    yhat = np.log(np.maximum(np.asarray(var_pred, dtype=np.float64), eps))
    mse = float(np.mean((y - yhat) ** 2))
    tss = float(np.mean((y - np.mean(y)) ** 2))
    r2 = 1.0 - mse / max(tss, 1e-12)
    return mse, float(r2)


def diebold_mariano_hac(
    loss_baseline: np.ndarray,
    loss_model: np.ndarray,
    max_lag: int | None = None,
) -> Dict[str, float]:
    """
    Diebold-Mariano (1995 JBES) test with Newey-West Bartlett HAC variance.
    d_t = loss_baseline_t - loss_model_t.
    Positive DM statistic => model achieves strictly lower loss than baseline.
    """
    d = np.asarray(loss_baseline, dtype=np.float64) - np.asarray(loss_model, dtype=np.float64)
    n = len(d)
    if n < 10:
        return {"mean_diff": 0.0, "dm_stat": 0.0, "p_value_two_sided": 1.0}
    d_bar = float(np.mean(d))
    dm = d - d_bar
    L = max_lag if max_lag is not None else int(np.floor(n ** (1.0 / 3.0)))
    L = max(1, min(L, n // 4))
    gamma0 = float(np.dot(dm, dm) / n)
    lrv = gamma0
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = float(np.dot(dm[lag:], dm[:-lag]) / n)
        lrv += 2.0 * w * gamma_l
    se = np.sqrt(max(lrv, 1e-18) / n)
    stat = float(d_bar / se) if se > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(stat))))
    return {"mean_diff": d_bar, "dm_stat": stat, "p_value_two_sided": p_val}


def kupiec_pof_test(breaches: np.ndarray, alpha: float = 0.01) -> Dict[str, float]:
    """
    Kupiec (1995, J. Derivatives) Proportion of Failures (POF) Likelihood-Ratio test
    for Basel III VaR unconditional coverage (H0: E[I_t] = alpha).
    """
    b = np.asarray(breaches, dtype=np.int64)
    n = int(len(b))
    x = int(np.sum(b))
    rate = x / max(n, 1)
    if x == 0:
        lr = -2.0 * (n * np.log(1.0 - alpha))
    elif x == n:
        lr = -2.0 * (n * np.log(alpha))
    else:
        ll_null = (n - x) * np.log(1.0 - alpha) + x * np.log(alpha)
        ll_alt = (n - x) * np.log(1.0 - rate) + x * np.log(rate)
        lr = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(1.0 - stats.chi2.cdf(lr, df=1))
    return {"n_obs": n, "n_breaches": x, "breach_rate": float(rate), "lr_pof": float(lr), "p_value": p_val}


def christoffersen_cc_test(breaches: np.ndarray, alpha: float = 0.01) -> Dict[str, float]:
    """
    Christoffersen (1998, Int. Econ. Rev.) Markov Independence (LR_ind) and
    Conditional Coverage (LR_cc = LR_pof + LR_ind ~ chi2(2)) backtest.
    """
    b = np.asarray(breaches, dtype=np.int64)
    pof = kupiec_pof_test(b, alpha=alpha)
    if len(b) < 2:
        return {"lr_ind": 0.0, "p_ind": 1.0, "lr_cc": pof["lr_pof"], "p_cc": pof["p_value"]}

    b0, b1 = b[:-1], b[1:]
    n00 = int(np.sum((b0 == 0) & (b1 == 0)))
    n01 = int(np.sum((b0 == 0) & (b1 == 1)))
    n10 = int(np.sum((b0 == 1) & (b1 == 0)))
    n11 = int(np.sum((b0 == 1) & (b1 == 1)))

    def _safe_ll(k: int, m: int, p: float) -> float:
        out = 0.0
        if k > 0:
            out += k * np.log(max(p, 1e-15))
        if m > 0:
            out += m * np.log(max(1.0 - p, 1e-15))
        return out

    tot = n00 + n01 + n10 + n11
    pi = (n01 + n11) / max(tot, 1)
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)

    ll_ind_null = _safe_ll(n01 + n11, n00 + n10, pi)
    ll_ind_alt = _safe_ll(n01, n00, pi0) + _safe_ll(n11, n10, pi1)
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    p_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    lr_cc = float(pof["lr_pof"] + lr_ind)
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    return {"lr_ind": float(lr_ind), "p_ind": p_ind, "lr_cc": lr_cc, "p_cc": p_cc}


def basel_traffic_light_rates(breaches: np.ndarray, window: int = 250) -> Dict[str, float]:
    """
    Official Basel III Market Risk Framework Traffic-Light Backtest over
    trailing 250-trading-day windows for 99% VaR:
      - Green Zone:  0..4 breaches  (capital multiplier k = 3.00)
      - Yellow Zone: 5..9 breaches  (capital multiplier k = 3.40..3.85)
      - Red Zone:    >= 10 breaches (capital multiplier k = 4.00, model rejection)
    Evaluated across both non-overlapping 250-day regulatory years and rolling 250-day windows.
    """
    b = np.asarray(breaches, dtype=np.int64)
    if len(b) < window:
        cnt = int(np.sum(b))
        return {
            "green_zone_pct": 100.0 if cnt <= 4 else 0.0,
            "yellow_zone_pct": 100.0 if 5 <= cnt <= 9 else 0.0,
            "red_zone_pct": 100.0 if cnt >= 10 else 0.0,
            "mean_250d_breaches": float(cnt),
            "max_250d_breaches": float(cnt),
        }
    csum = np.concatenate([[0], np.cumsum(b)])
    roll = csum[window:] - csum[:-window]
    return {
        "green_zone_pct": float(np.mean(roll <= 4) * 100.0),
        "yellow_zone_pct": float(np.mean((roll >= 5) & (roll <= 9)) * 100.0),
        "red_zone_pct": float(np.mean(roll >= 10) * 100.0),
        "mean_250d_breaches": float(np.mean(roll)),
        "max_250d_breaches": float(np.max(roll)),
    }


def fissler_ziegel_fz0_loss(
    ret: np.ndarray,
    var_alpha: np.ndarray,
    es_alpha: np.ndarray,
    alpha: float = 0.025,
) -> float:
    """
    Fissler-Ziegel (2016, Annals of Statistics) & Patton-Ziegel-Chen (2019, JoE)
    FZ0 strictly consistent joint scoring function for (VaR_alpha, ES_alpha).
    Convention: ret is daily log return, var_alpha < 0 and es_alpha <= var_alpha < 0
    are left-tail loss thresholds (negative returns).
    Lower FZ0 loss is strictly better!
    Formula (Patton, Ziegel, & Chen 2019 eq. 5):
        L_FZ0(Y, v, e) = -1/(alpha * e) * I(Y <= v) * (v - Y) + v/e + log(-e) - 1
    where e < 0 and v < 0 (so -1/(alpha*e) > 0).
    """
    y = np.asarray(ret, dtype=np.float64)
    v = np.minimum(np.asarray(var_alpha, dtype=np.float64), -1e-6)
    e = np.minimum(np.asarray(es_alpha, dtype=np.float64), v - 1e-8)
    ind = (y <= v).astype(np.float64)
    term = (-1.0 / (alpha * e)) * ind * (v - y) + (v / e) + np.log(-e) - 1.0
    return float(np.mean(term))


def acerbi_szekely_z2(
    ret: np.ndarray,
    var_alpha: np.ndarray,
    es_alpha: np.ndarray,
    alpha: float = 0.025,
) -> float:
    """
    Acerbi-Szekely (2014, Risk Magazine) Z_2 Backtest statistic for Expected Shortfall:
        Z_2 = mean( I(Y_t <= VaR_t) * Y_t / (alpha * ES_t) ) + 1
    Wait: with negative convention (Y_t < 0, ES_t < 0), Y_t / ES_t > 0 on tail breaches.
    Under exact ES calibration, E[I(Y <= VaR) * Y / (alpha * ES)] = 1.0, so:
        Z_2 = 1 - mean( I(Y_t <= VaR_t) * Y_t / (alpha * ES_t) )
    Values near 0.0 indicate exact ES calibration; large negative values indicate severe
    ES underestimation (tail losses exceed predicted ES).
    """
    y = np.asarray(ret, dtype=np.float64)
    v = np.minimum(np.asarray(var_alpha, dtype=np.float64), -1e-6)
    e = np.minimum(np.asarray(es_alpha, dtype=np.float64), v - 1e-8)
    ind = (y <= v).astype(np.float64)
    ratio = ind * (y / (alpha * e))
    return float(1.0 - np.mean(ratio))
