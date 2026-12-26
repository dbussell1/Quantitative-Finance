"""Smoke tests: the SJM must recover synthetic regimes well above chance,
and the full pipeline must run end-to-end on a small sample."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from factor_regime import (FACTOR_COLUMNS, FactorRegimeXGB, SparseJumpModel,
                           generate_synthetic_factors, performance_summary,
                           regime_accuracy, regime_features, tilt_backtest,
                           walk_forward_regimes)


def _fit_labels(df):
    feats = regime_features(df[FACTOR_COLUMNS])
    labels = SparseJumpModel(n_states=2, jump_penalty=10.0, sparsity=0.5,
                             random_state=0).fit_predict(feats.to_numpy())
    return feats, labels


def test_sjm_recovers_regimes_better_than_chance():
    df = generate_synthetic_factors(n_periods=480, seed=7)
    feats, labels = _fit_labels(df)
    acc = regime_accuracy(pd.Series(labels, index=feats.index),
                          df["regime"].loc[feats.index])
    assert acc > 0.7, f"SJM regime accuracy too low: {acc:.3f}"


def test_sjm_regimes_are_persistent():
    df = generate_synthetic_factors(n_periods=480, seed=7)
    _, labels = _fit_labels(df)
    switches = int((np.diff(labels) != 0).sum())
    # A jump model should produce a handful of blocks, not flicker monthly.
    assert switches < 60, f"Too many regime switches: {switches}"


def test_pipeline_end_to_end_small_sample():
    df = generate_synthetic_factors(n_periods=300, seed=3)
    factors = df[FACTOR_COLUMNS]
    feats, fitted = _fit_labels(df)
    labels = np.full(len(df), np.nan)
    labels[df.index.get_indexer(feats.index)] = fitted

    model = FactorRegimeXGB(n_estimators=50).fit(factors.iloc[:200], labels[:200])
    preds = model.predict(factors, labels)
    assert {"pred_next_MKT", "prob_next_crisis"} <= set(preds.columns)
    assert preds["prob_next_crisis"].between(0, 1).all()

    calls = walk_forward_regimes(factors, min_train=120, refit_every=6)
    bt = tilt_backtest(factors, calls, cost_bps=10.0)
    assert len(bt) > 100
    summary = performance_summary(bt["strategy"])
    assert np.isfinite(summary["sharpe"])
