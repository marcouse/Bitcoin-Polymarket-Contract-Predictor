# MAGI V8 Phase 1 — Meta-model research

**Status:** Initial implementation committed; validation pending. Research-only.
**Branch:** `experiment/v8-meta-model-phase1`
**Parent:** V7 closed branch `experiment/v7-regime-aware`
**Scope:** Combine the five V5 base-model probability streams using a regularized logistic meta-model.

## Why this is the first V8 experiment

V7 found only a marginal selective-accuracy difference between its primary ensemble and control, found no support for promoting regime-specific thresholds, and found that Platt/isotonic calibration did not beat raw probabilities on the reported Brier, log-loss and ECE comparisons. V8 therefore does not make calibration or regime-threshold tuning the main path. It tests whether the existing diverse base-model forecasts contain complementary information that a second-stage learner can combine.

## Design

- Inputs: prequential V5 holdout predictions for V4 logistic, V5 logistic, histogram gradient boosting, extra trees, and the logistic/boosting ensemble.
- Each input row must have one prediction from every base model and exactly matching timestamp/outcome metadata.
- Meta-model: fixed StandardScaler + regularized LogisticRegression (C=0.5).
- Chronological split: 50% meta-training, 25% validation diagnostic, 25% untouched final test.
- Baselines on the same final test: each individual base model, equal-weight mean, and median probability.
- A fixed 5-percentage-point margin selective slice is reported as a descriptive metric; no threshold is selected using final-test labels.
- The model is fitted only on the earliest segment. Validation and final test outcomes are not used for fitting.

## Promotion gates

V8 is not promoted based on one accuracy number. Before considering it as the new reference:
1. All repository tests and V8-specific tests pass.
2. The final test is compared against the strongest baseline with paired block-bootstrap uncertainty intervals for accuracy and proper scoring rules.
3. Multiple rolling-origin folds reproduce the gain, without selecting the best result after inspecting holdouts.
4. Ablations establish whether any gain comes from genuine diversity rather than one dominant base model.
5. The full experiment is repeated on newly collected forward-time data.
6. Settlement-source mismatch and execution costs remain explicit limitations until addressed.

## Safety and interpretation

- This is not a live predictor deployment or trading recommendation.
- No production app behavior, main branch, live trading, or capital allocation is changed.
- Coinbase OHLCV remains a proxy for the Polymarket-resolved outcome.
- Directional accuracy is not profitability. Contract prices, fills, fees, spread and slippage are not modeled.
- Confidence values are not guaranteed win probabilities.

## Current implementation files

- `v8_meta_model.py`: validation, fitting, baselines, reports and final predictions.
- `tests/test_v8_meta_model.py`: alignment, missing-prediction and output tests.
- `.github/workflows/v8-meta-model.yml`: 90-day research workflow.
