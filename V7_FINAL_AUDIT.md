# MAGI V7 Final Research Audit

**Status:** V7 research milestone closed; no production or live-trading promotion.
**Branch:** `experiment/v7-regime-aware`
**Validated code commit:** `66253a58d7fb983e601790afb93dc0324fba5e5c`
**Audit documentation commit:** `253f43cd35d77bc5bc3c42ca03c4860ae2109f5b`
**90-day workflow:** [Run #13](https://github.com/marcouse/Bitcoin-Polymarket-Contract-Predictor/actions/runs/52637244322)
**Artifact:** [v7-selective-prediction-report](https://github.com/marcouse/Bitcoin-Polymarket-Contract-Predictor/actions/runs/52637244322/artifacts/18196255163)

## Audit decision

V7 is closed as a completed historical research milestone. The global selective-prediction policy remains the reference baseline. Regime-specific thresholding remains experimental and is not promoted. Probability calibration is not approved as a default transformation based on these results; raw probabilities remain the comparison baseline pending a separate, prospective calibration study.

This closure means the implementation, tests, historical validation and limitations have been reviewed. It does **not** mean MAGI is validated for live trading, that V7 improves expected value, or that future performance is established.

## 90-day data and validation

- 25,585 matched resolved Polymarket BTC five-minute markets.
- Chronological V5 split: 15,351 initial training rows, 5,117 validation rows and 5,117 untouched test rows.
- Model selection used the lowest chronological validation Brier score; holdout metrics were not used to select the model.
- Selected candidate: `logistic_hgb_ensemble`.
- Feature inputs: completed Coinbase BTC-USD one-minute OHLCV candles available before each five-minute boundary.
- The settlement outcome is Polymarket-resolved, but the feature price feed is Coinbase; Coinbase is not the official Polymarket settlement oracle/index.

## V5 directional holdout

Selected ensemble on the untouched 5,117-row holdout:

| Metric | Result |
|---|---:|
| Directional accuracy | 58.28% |
| Balanced accuracy | 58.27% |
| Brier score | 0.239545 |
| Log loss | 0.671845 |

Confidence-margin slices are descriptive subsets of the same holdout, not separate independent tests:

| Absolute probability margin from 50% | Signals | Coverage | Accuracy | Wilson 95% interval |
|---|---:|---:|---:|---:|
| 2% | 4,524 | 88.41% | 59.24% | 57.80–60.66% |
| 5% | 3,551 | 69.40% | 60.97% | 59.35–62.56% |
| 10% | 1,865 | 36.45% | 65.58% | 63.39–67.70% |
| 15% | 454 | 8.87% | 72.47% | 68.18–76.37% |

The narrowest/highest-accuracy slice has materially lower coverage and a wider interval. These slices must not be interpreted as guaranteed confidence or future accuracy.

## V7 chronological selective evaluation

V7 uses a 40/30/30 chronological split: fit calibration on the first 40%, select a threshold on the next 30%, and evaluate on the final 30%.

| Metric | Primary ensemble | V4 control |
|---|---:|---:|
| Final selective accuracy | 57.632% | 57.464% |
| Final coverage | 91.276% | 89.844% |
| Final selective signals | 1,402 | 1,380 |
| Calibrated Brier | 0.241936 | 0.243767 |
| Raw Brier | 0.241409 | 0.243036 |

The primary's selective-accuracy difference versus control is small (+0.168 percentage points). Platt calibration worsened Brier score, log loss and ECE versus raw probabilities on the primary final segment. The primary calibrated Brier was 0.241936 versus 0.241409 raw.

## Three-part robustness validation

The automated V7 robustness gate passed all eight configured criteria:

- 18 folds with a validation-supported Platt threshold.
- Pooled selective accuracy: 58.604%.
- Pooled coverage: 81.194%.
- Positive selective lift in 12 folds.
- Paired block-bootstrap selective lift: +0.910 percentage points; 95% interval +0.159 to +1.611 pp; two-sided p=0.015.
- Threshold margin range: 0.06.
- 18 folds with at least 30 accepted signals.
- Four observed volatility/trend regime groups.

**Calibration comparison:** across the primary model's rolling folds, no calibration transformation was superior to raw probabilities on the reported mean Brier/log-loss/ECE metrics. Raw/no calibration: mean Brier 0.239506, mean log loss 0.671743, mean ECE 0.066482. Platt: 0.241531, 0.675743, 0.088083. Isotonic: 0.244254, 0.738093, 0.087846. Platt was the configured robustness threshold procedure, but these results do not justify treating its output as better-calibrated probabilities.

The positive selective-lift result is a historical within-window result, not independent future-market replication.

## Regime-aware experiment

On 4,400 rolling test rows:

| Policy | Signals | Coverage | Selective accuracy |
|---|---:|---:|---:|
| Global threshold | 2,923 | 66.432% | 58.604% |
| Regime-aware threshold | 2,892 | 65.727% | 58.610% |

Regime-aware minus global selective accuracy was +0.006 percentage points; paired block-bootstrap 95% interval -0.140 to +0.211 pp; p=0.9477. Regime-specific threshold support appeared in only two regime categories (12 folds for HIGH_VOL/TRENDING and one fold for LOW_VOL/TRENDING).

**Decision:** retain regime-aware thresholding as an experimental diagnostic only. Do not make it the production/default policy or claim it improves the global baseline.

## Completion and boundaries

- Repository test stage passed in workflow #13.
- Dataset, V5, V7, robustness and regime-aware stages all completed successfully.
- Consolidated report artifact uploaded (521,265 bytes).
- No failed workflow steps.
- The experiment branch is **diverged from main**: comparison reported 104 commits ahead and 621 behind. This branch has not been merged. Do not merge it as-is; integration would require a separate, deliberate reconciliation and validation.
- No main-branch merge, deployment, live-trading change or capital allocation is authorized by this audit.

Outstanding research before any live-readiness claim: independent forward-time replication, settlement-source alignment, probability calibration evaluation on a truly untouched future period, and execution-aware analysis incorporating market prices, fills, fees, spread and slippage.

**Final disposition:** V7 research milestone closed on its experiment branch. Global selective prediction remains the reference; calibration remains unproven as an improvement; regime adaptation remains experimental. V8 may be considered only after this V7 closure.
