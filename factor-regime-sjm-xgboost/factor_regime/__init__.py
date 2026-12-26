"""factor_regime: sparse jump model regimes + XGBoost factor modelling."""

from .data import (FACTOR_COLUMNS, generate_synthetic_factors,
                   load_fama_french_csv, regime_features)
from .sparse_jump import SparseJumpModel
from .xgb_model import FactorRegimeXGB, make_dataset, make_features
from .backtest import (performance_summary, regime_accuracy, tilt_backtest,
                       walk_forward_regimes)

__all__ = [
    "FACTOR_COLUMNS",
    "generate_synthetic_factors",
    "regime_features",
    "load_fama_french_csv",
    "SparseJumpModel",
    "FactorRegimeXGB",
    "make_features",
    "make_dataset",
    "walk_forward_regimes",
    "tilt_backtest",
    "performance_summary",
    "regime_accuracy",
]
