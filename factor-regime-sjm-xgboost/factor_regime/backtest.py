"""Walk-forward evaluation of the SJM + regime-conditional factor tilts.

Two things are evaluated honestly, i.e. using only information available at
the time:

1. **Regime identification** -- the SJM is refit on an expanding window and
   the label of the *last* observation is taken as the current-regime call.
   Against synthetic data this can be scored against the known ground truth.
2. **A regime-conditional factor-tilt portfolio** -- factor weights depend
   only on the currently identified regime (calm: overweight momentum and
   market; crisis: cut market/momentum, lean on value and quality).
   Switching weights incurs a transaction cost proportional to turnover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FACTOR_COLUMNS, regime_features
from .sparse_jump import SparseJumpModel

# Portfolio weights over [MKT, SMB, HML, WML, QMJ] per regime.
TILT_WEIGHTS = {
    0: np.array([0.35, 0.10, 0.15, 0.30, 0.10]),   # calm: ride momentum
    1: np.array([0.10, 0.05, 0.35, -0.10, 0.60]),  # crisis: defensive, short momentum
}
BENCHMARK_WEIGHTS = np.array([0.40, 0.15, 0.15, 0.15, 0.15])  # static, regime-blind


def walk_forward_regimes(factors: pd.DataFrame, min_train: int = 120,
                         refit_every: int = 3, **sjm_kwargs) -> pd.Series:
    """Expanding-window SJM regime calls, one per period after warm-up.

    The model is refit every ``refit_every`` periods on all data up to and
    including ``t``; between refits, new observations are assigned by running
    the fitted model's dynamic program on the history so far and taking the
    final label.  (Using the *fitted* full-sample labels instead would leak
    future information into the regime call -- the classic look-ahead trap
    in regime-switching backtests.)
    """
    feats = regime_features(factors[FACTOR_COLUMNS])
    X = feats.to_numpy()
    calls = pd.Series(index=feats.index, dtype=float)
    model = None
    for t in range(min_train, len(X)):
        if model is None or (t - min_train) % refit_every == 0:
            model = SparseJumpModel(**sjm_kwargs).fit(X[: t + 1])
            calls.iloc[t] = model.labels_[-1]
        else:
            calls.iloc[t] = model.predict(X[: t + 1])[-1]
    return calls


def tilt_backtest(factors: pd.DataFrame, regime_calls: pd.Series,
                  cost_bps: float = 10.0) -> pd.DataFrame:
    """Apply regime-conditional tilts with a one-period execution lag.

    The regime called at ``t`` sets the weights held over ``t+1``.
    Returns a DataFrame with the strategy and static-benchmark monthly
    returns (net of transaction costs on the strategy).
    """
    # Calls may start later than the factor sample (feature warm-up window);
    # align them onto the factor index, treating the warm-up as "no call".
    regime_calls = regime_calls.reindex(factors.index)
    R = factors[FACTOR_COLUMNS].to_numpy()
    idx = factors.index
    strat = pd.Series(index=idx, dtype=float)
    bench = pd.Series(index=idx, dtype=float)
    prev_w = np.zeros(len(FACTOR_COLUMNS))
    for t in range(len(idx) - 1):
        call = regime_calls.iloc[t]
        if np.isnan(call):
            continue
        w = TILT_WEIGHTS[int(call)]
        turnover = np.abs(w - prev_w).sum()
        cost = turnover * cost_bps / 10_000.0
        strat.iloc[t + 1] = w @ R[t + 1] - cost
        bench.iloc[t + 1] = BENCHMARK_WEIGHTS @ R[t + 1]
        prev_w = w
    return pd.DataFrame({"strategy": strat, "benchmark": bench}).dropna()


def performance_summary(returns: pd.Series, periods_per_year: int = 12) -> dict:
    """Annualised return, volatility, Sharpe and maximum drawdown."""
    r = returns.dropna()
    if len(r) == 0:
        return dict(ann_return=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    ann_return = r.mean() * periods_per_year
    ann_vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    equity = (1.0 + r).cumprod()
    max_dd = (equity / equity.cummax() - 1.0).min()
    return dict(ann_return=float(ann_return), ann_vol=float(ann_vol),
                sharpe=float(sharpe), max_dd=float(max_dd))


def regime_accuracy(predicted: pd.Series, truth: pd.Series) -> float:
    """Fraction of periods where the regime call matches ground truth.

    Labels are aligned by construction (both use 0 = calm, 1 = crisis; the
    SJM orders states by centroid risk).  For robustness we also check the
    flipped labelling and report the better of the two -- with a note in the
    demo output when flipping was needed.
    """
    df = pd.DataFrame({"p": predicted, "t": truth}).dropna()
    if len(df) == 0:
        return float("nan")
    direct = (df["p"] == df["t"]).mean()
    flipped = (df["p"] == (1 - df["t"])).mean()
    return float(max(direct, flipped))
