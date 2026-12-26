#!/usr/bin/env python3
"""End-to-end demo: SJM regime detection + XGBoost + walk-forward backtest.

Runs on synthetic factor data (with known ground-truth regimes) by default:

    python run_demo.py [--periods 720] [--seed 42] [--out results]

To run on real data instead, download a monthly factor file from the Ken
French data library and pass it with ``--ff-csv path/to/file.csv`` (regime
accuracy is then not available, since real data has no ground truth).
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from factor_regime import (FACTOR_COLUMNS, FactorRegimeXGB, SparseJumpModel,
                           generate_synthetic_factors, load_fama_french_csv,
                           performance_summary, regime_accuracy,
                           regime_features, tilt_backtest,
                           walk_forward_regimes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--periods", type=int, default=720)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ff-csv", type=str, default=None,
                    help="Optional Fama-French CSV; overrides synthetic data.")
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Data
    # ------------------------------------------------------------------ #
    if args.ff_csv:
        df = load_fama_french_csv(args.ff_csv)
        cols = [c for c in df.columns if c in FACTOR_COLUMNS] or list(df.columns[:5])
        factors = df[cols]
        truth = None
        print(f"Loaded {len(factors)} monthly observations from {args.ff_csv}")
    else:
        df = generate_synthetic_factors(n_periods=args.periods, seed=args.seed)
        factors = df[FACTOR_COLUMNS]
        truth = df["regime"]
        print(f"Synthetic data: {len(factors)} months, "
              f"crisis share = {truth.mean():.1%}")

    # SJM input: engineered features (returns + trailing volatility).
    feats = regime_features(factors)
    X = feats.to_numpy()

    # ------------------------------------------------------------------ #
    # 2. Sparse jump model (full-sample fit)
    # ------------------------------------------------------------------ #
    sjm = SparseJumpModel(n_states=2, jump_penalty=10.0, sparsity=0.5,
                          random_state=0).fit(X)
    # Regime labels aligned back onto the factor index (NaN during warm-up).
    regime_series = pd.Series(np.nan, index=factors.index)
    regime_series.loc[feats.index] = sjm.labels_
    print("\nSJM feature weights (which features drive the regimes):")
    for name, w in sorted(zip(feats.columns, sjm.feature_weights_),
                          key=lambda kv: -kv[1]):
        print(f"  {name:>8}: {w:.3f}")
    print(f"Regime switches in fitted sample: {int((np.diff(sjm.labels_) != 0).sum())}")
    if truth is not None:
        acc_full = regime_accuracy(pd.Series(sjm.labels_, index=feats.index),
                                   truth.loc[feats.index])
        print(f"SJM regime accuracy vs ground truth (full-sample fit): {acc_full:.3f}")

    # ------------------------------------------------------------------ #
    # 3. XGBoost layer (train on first 70%, evaluate on the rest)
    # ------------------------------------------------------------------ #
    split = int(0.7 * len(factors))
    labels_arr = regime_series.to_numpy(dtype=float)
    xgb = FactorRegimeXGB().fit(factors.iloc[:split], labels_arr[:split])
    preds = xgb.predict(factors, labels_arr)
    eval_mask = preds.index >= factors.index[split]
    if truth is not None:
        y_regime = truth.shift(-1).loc[preds.index]
        mask = eval_mask & y_regime.notna()
        clf_acc = accuracy_score(y_regime[mask].astype(int),
                                 (preds.loc[mask, "prob_next_crisis"] > 0.5).astype(int))
        y_ret = factors["MKT"].shift(-1).loc[preds.index]
        mask_r = eval_mask & y_ret.notna()
        dir_acc = (np.sign(preds.loc[mask_r, "pred_next_MKT"])
                   == np.sign(y_ret[mask_r])).mean()
        print(f"\nXGBoost (backend: {'xgboost' if xgb.uses_xgboost else 'sklearn fallback'})")
        print(f"  Next-regime classification accuracy (hold-out): {clf_acc:.3f}")
        print(f"  Next-month market direction accuracy (hold-out): {dir_acc:.3f}")
    print("  Top features (return model):")
    for name, imp in xgb.feature_importance().head(5).items():
        print(f"    {name}: {imp:.3f}")

    # ------------------------------------------------------------------ #
    # 4. Walk-forward backtest of regime-conditional tilts
    # ------------------------------------------------------------------ #
    calls = walk_forward_regimes(factors, min_train=120, refit_every=3,
                                 jump_penalty=10.0, sparsity=0.5)
    bt = tilt_backtest(factors, calls, cost_bps=10.0)
    if truth is not None:
        acc_wf = regime_accuracy(calls, truth)
        print(f"\nWalk-forward regime accuracy (expanding window): {acc_wf:.3f}")

    print("\nBacktest summary (monthly factors, 10 bps per unit turnover):")
    rows = {}
    for col in ("strategy", "benchmark"):
        rows[col] = performance_summary(bt[col])
    table = pd.DataFrame(rows).T[["ann_return", "ann_vol", "sharpe", "max_dd"]]
    table.columns = ["Ann. return", "Ann. vol", "Sharpe", "Max drawdown"]
    print(table.round(3).to_string())

    # ------------------------------------------------------------------ #
    # 5. Plots
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(factors.index, factors["MKT"].cumsum(), lw=0.8,
                 color="grey", label="Cumulative MKT")
    if truth is not None:
        axes[0].fill_between(feats.index, -0.6, 1.6,
                             where=truth.loc[feats.index].to_numpy() == 1,
                             color="red", alpha=0.15, step="mid",
                             label="True crisis regime")
    axes[0].step(feats.index, sjm.labels_, where="mid", lw=0.9,
                 color="navy", label="SJM fitted regime")
    axes[0].set_ylabel("Regime")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].set_title("Sparse jump model regimes vs ground truth")

    equity = (1 + bt.fillna(0)).cumprod()
    axes[1].plot(equity.index, equity["strategy"], lw=1.1, label="Regime-tilt strategy")
    axes[1].plot(equity.index, equity["benchmark"], lw=1.1, label="Static benchmark")
    axes[1].set_ylabel("Growth of 1")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].set_title("Walk-forward backtest (net of transaction costs)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "regimes.png"), dpi=120)
    fig2, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(equity.index, equity["strategy"], lw=1.1, label="Regime-tilt strategy")
    ax.plot(equity.index, equity["benchmark"], lw=1.1, label="Static benchmark")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Equity curve -- walk-forward regime tilts")
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.out, "equity_curve.png"), dpi=120)
    print(f"\nPlots saved to {args.out}/regimes.png and {args.out}/equity_curve.png")


if __name__ == "__main__":
    main()
