"""XGBoost layer: regime-conditional factor return prediction.

The sparse jump model says *which regime we are in*; this module asks what
that implies for *next period's* factor returns.  Features are lagged factor
returns, trailing realised volatility, the SJM regime label, and -- the key
step -- interactions between the regime and the lagged factors, so the
gradient-boosted trees can learn genuinely regime-conditional relationships
(e.g. momentum continuation in calm periods vs. momentum crashes in crises)
rather than one global mapping.

Two models are trained:

* a **regressor** for next-period market return, and
* a **classifier** for next-period crisis-regime probability (a persistence /
  transition early-warning).

XGBoost is used when installed; otherwise the module falls back to
scikit-learn's ``HistGradientBoosting`` models with the same interface, so
the demo runs in any environment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from xgboost import XGBClassifier, XGBRegressor
    _HAS_XGB = True
except ImportError:  # pragma: no cover - environment dependent
    from sklearn.ensemble import HistGradientBoostingClassifier as XGBClassifier
    from sklearn.ensemble import HistGradientBoostingRegressor as XGBRegressor
    _HAS_XGB = False


def make_features(factors: pd.DataFrame, regimes: np.ndarray,
                  lags: int = 3, vol_window: int = 6) -> pd.DataFrame:
    """Build the supervised feature matrix.

    Row ``t`` contains information available at the end of period ``t``:
    factor returns at lags 1..``lags``, trailing volatility, the SJM regime
    at ``t`` (one-hot), and regime x lag-1 factor interactions.  Targets are
    attached separately by :func:`make_dataset` so nothing from ``t+1``
    leaks into the features.
    """
    cols = list(factors.columns)
    feats = {}
    for lag in range(1, lags + 1):
        for c in cols:
            feats[f"{c}_lag{lag}"] = factors[c].shift(lag)
    for c in cols:
        feats[f"{c}_vol{vol_window}"] = factors[c].rolling(vol_window).std().shift(1)
    regime = pd.Series(regimes, index=factors.index, dtype=float)
    feats["regime"] = regime
    for c in cols:
        feats[f"regime_x_{c}"] = regime * factors[c].shift(1)
    return pd.DataFrame(feats, index=factors.index)


def make_dataset(factors: pd.DataFrame, regimes: np.ndarray,
                 lags: int = 3, vol_window: int = 6) -> pd.DataFrame:
    """Features plus targets: ``next_MKT`` and ``next_regime``."""
    X = make_features(factors, regimes, lags=lags, vol_window=vol_window)
    X["next_MKT"] = factors["MKT"].shift(-1)
    X["next_regime"] = pd.Series(regimes, index=factors.index).shift(-1)
    return X.dropna()


class FactorRegimeXGB:
    """Regime-interacted gradient boosting for factor returns."""

    def __init__(self, lags: int = 3, vol_window: int = 6, **xgb_kwargs):
        self.lags = lags
        self.vol_window = vol_window
        params = dict(n_estimators=300, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, random_state=0)
        params.update(xgb_kwargs)
        self.params = params
        self.uses_xgboost = _HAS_XGB

    def fit(self, factors: pd.DataFrame, regimes: np.ndarray) -> "FactorRegimeXGB":
        data = make_dataset(factors, regimes, self.lags, self.vol_window)
        self.feature_names_ = [c for c in data.columns
                               if c not in ("next_MKT", "next_regime")]
        X = data[self.feature_names_]
        self.return_model_ = XGBRegressor(**self.params).fit(X, data["next_MKT"])
        self.regime_model_ = XGBClassifier(**self.params).fit(
            X, data["next_regime"].astype(int))
        self.train_index_ = data.index
        return self

    def predict(self, factors: pd.DataFrame, regimes: np.ndarray) -> pd.DataFrame:
        """Out-of-sample style predictions for every usable row."""
        X = make_features(factors, regimes, self.lags, self.vol_window)
        X = X.loc[:, self.feature_names_].dropna()
        out = pd.DataFrame(index=X.index)
        out["pred_next_MKT"] = self.return_model_.predict(X)
        out["prob_next_crisis"] = self.regime_model_.predict_proba(X)[:, 1]
        return out

    def feature_importance(self) -> pd.Series:
        imp = getattr(self.return_model_, "feature_importances_", None)
        if imp is None:
            return pd.Series(dtype=float)
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)
