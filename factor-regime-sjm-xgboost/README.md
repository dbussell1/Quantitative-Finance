# Factor Regimes: Sparse Jump Models + XGBoost

A small, self-contained research sample on **regime detection for equity
factor returns**: a from-scratch **sparse jump model (SJM)** identifies
persistent calm/crisis regimes in monthly factor returns (market, size,
value, momentum, quality), and an **XGBoost** layer then models next-period
factor behaviour *conditional on the identified regime*. A walk-forward
backtest evaluates both the regime calls and a simple regime-conditional
factor-tilt portfolio.

> **Provenance.** This project is an original, illustrative code sample
> written for this repository. It is a synthesis of published methodology
> (see references) and the author's general research interests in ML-based
> regime detection for factor portfolios. It is **not** code from any
> employer, contains no proprietary data or models, and runs entirely on
> synthetic data by default. Nothing here is investment advice, and the
> backtest numbers are properties of the synthetic data-generating process,
> not evidence of a tradable strategy.

## Motivation

Factor returns are strongly regime-dependent: momentum that compounds
steadily in calm markets can crash violently in crises; value and quality
behave very differently when volatility triples. A single global return
model averages these states together and learns neither. The pipeline here
separates the two problems:

1. **When are we in which regime?** -- answered by the sparse jump model,
   which is built for persistent, interpretable state identification.
2. **Given the regime, what happens next?** -- answered by gradient
   boosting with explicit regime-interaction features.

## Method

### Sparse jump model (`factor_regime/sparse_jump.py`)

Jump models segment a multivariate series into persistent states by
minimising fit loss plus a penalty `lambda` per regime switch. The sparse
variant, in the style of **Shu, Mulvey & Nie** and related work on sparse
jump models for regime identification in factor/market data, adds
feature-level sparsity so identification concentrates on the features that
actually separate the states.

Implementation (alternating optimisation, all steps exact or closed-form):

- **Centroids**: per-state means of the assigned observations.
- **Sparse feature weights**: per-feature between-state separation is
  soft-thresholded (threshold = `gamma` x mean separation) and renormalised,
  in the spirit of sparse clustering (Witten & Tibshirani).
- **State sequence**: given centroids and weights, the globally optimal
  sequence under the jump penalty is recovered by dynamic programming
  (Viterbi-style recursion) -- no greedy heuristics.

States are ordered by centroid risk, so with two states 0 = calm,
1 = crisis. A key design choice, following the SJM literature, is the input
feature set (`factor_regime.data.regime_features`): raw returns plus each
factor's trailing 6-month realised volatility. Crises are primarily
volatility events, and the fitted weights confirm it -- on the synthetic
sample the volatility features take essentially all the weight.

### XGBoost layer (`factor_regime/xgb_model.py`)

Features: lagged factor returns (lags 1-3), trailing volatility, the SJM
regime label, and **regime x factor interaction terms**. Two models:

- a regressor for next-period market return, and
- a classifier for next-period crisis probability (persistence/transition
  early warning).

If `xgboost` is not installed, the module falls back to scikit-learn's
`HistGradientBoosting` models behind the same interface.

### Walk-forward evaluation (`factor_regime/backtest.py`)

- The SJM is refit on an expanding window; the regime call at `t` is the
  last label of the window ending at `t`. (Scoring full-sample fitted
  labels instead would leak future information -- the standard look-ahead
  trap in regime backtests, avoided here and used only for the clearly
  labelled full-sample diagnostic.)
- The tilt portfolio: calm -> overweight market/momentum; crisis -> cut
  market, short momentum, overweight value/quality. Weights set at `t` are
  held over `t+1`; switching costs 10 bps per unit of turnover.

## Results on the synthetic sample (seed 42, 720 months)

Reproduce with `python run_demo.py`:

| Metric | Value |
|---|---|
| SJM regime accuracy vs ground truth (full-sample fit) | 0.897 |
| SJM regime accuracy (walk-forward, expanding window) | 0.830 |
| XGBoost next-regime accuracy (hold-out) | 0.796 |
| XGBoost next-month market direction accuracy (hold-out) | 0.542 |
| Tilt strategy Sharpe (net of costs) | 0.42 |
| Static benchmark Sharpe | 0.03 |
| Tilt strategy max drawdown | -36% |
| Static benchmark max drawdown | -55% |

These numbers describe the synthetic process (whose regimes were designed
to be recoverable), not real markets. Treat them as a pipeline sanity
check, not a performance claim.

## Layout

```
factor_regime/
    data.py          synthetic factor generator (known ground-truth regimes)
                     + regime feature engineering + Fama-French CSV loader
    sparse_jump.py   from-scratch sparse jump model (DP segmentation)
    xgb_model.py     regime-interacted XGBoost return/regime models
    backtest.py      walk-forward regime calls, tilt backtest, metrics
run_demo.py          end-to-end CLI: fit, evaluate, backtest, plots
notebooks/           walkthrough notebook
tests/               smoke tests (SJM accuracy, end-to-end pipeline)
results/             generated plots (regimes.png, equity_curve.png)
```

## Running

```bash
pip install -r requirements.txt
python run_demo.py                 # synthetic data, prints results, saves plots
python -m pytest tests/            # smoke tests
```

To run on real data, download a monthly factor file from the
[Ken French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
and pass it in:

```bash
python run_demo.py --ff-csv F-F_Research_Data_Factors.csv
```

(Regime accuracy is then unavailable -- real data has no ground truth.)

## Limitations

- **Synthetic data by default.** The generator hard-codes stylised regime
  differences (vol triples in crises, momentum crashes). Real factor data
  is messier, regimes are not binary, and recovery accuracy will be lower
  and unknowable.
- **Two states, monthly frequency.** A research simplification; production
  work would consider state count selection, higher-frequency features and
  probabilistic (rather than hard) regime assignments.
- **The tilt rules are illustrative**, hand-set to express the regime
  logic, not optimised -- optimising them on the same sample would be
  overfitting theatre.
- **Costs are stylised** (flat 10 bps per unit turnover); factor portfolios
  are not directly tradable instruments.
- The XGBoost direction accuracy (~0.54) is a useful honesty check: even
  knowing the regime, next-month return *signs* remain close to a coin
  flip. The value of the regime layer is in risk conditioning (drawdowns,
  sizing, hedging), not return prediction heroics.

## References (methodology)

- Shu, L., Mulvey, J. & Nie, Y. -- work on sparse jump models and
  regime-switching for financial time series / factor timing.
- Nystrup, P., Lindström, E. & Madsen, H. -- jump models for regime
  identification in financial markets.
- Bemporad, A. et al. -- jump linear systems / hybrid model segmentation.
- Witten, D. & Tibshirani, R. (2010) -- sparse clustering via feature
  weighting.
- Chen, T. & Guestrin, C. (2016) -- XGBoost.
