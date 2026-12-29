# MAGI V8 Architecture

## Status
V8 development branch: `experiment/v8-meta-model`.
V7 is closed as a development milestone. Its regime-aware policy remains research-only until independently replicated.

## Three independent computers
- **MELCHIOR — Technical computer:** price action, volatility, momentum, volume, market microstructure and technical feature production. It emits versioned, timestamped feature assessments and directional probabilities.
- **BALTHASAR — Quantitative computer:** statistical models, calibration, uncertainty, regime analysis, ensemble construction and out-of-sample validation. It must keep a simple baseline and incumbent champion for comparison.
- **CASPER — External-intelligence computer:** scheduled and event-driven collection of relevant external information, source provenance, timestamps, freshness and confidence. It must distinguish verified facts from low-confidence or conflicting reports.

Each computer has an explicit input/output contract and can be tested independently. The three outputs are not automatically averaged; the V8 integration layer must evaluate source reliability and missing/stale inputs before combining them.

## Persistent learning engine
The learning engine records immutable prediction-issued and outcome-verified events. Each prediction carries a unique market key, horizon, UTC decision/boundary times, model identity/version, probability, and feature provenance. Outcomes require a verification source and timestamp. Corrections are appended as new events; historical events are never silently overwritten.

Learning measurements include correctness, probability error, Brier score, log loss, coverage, and calibration/reliability by model and relevant cohorts. Updates are evidence-based, not reward/punishment heuristics.

A candidate model can replace the incumbent only after paired, chronological, out-of-sample comparison on the same resolved markets, with minimum sample requirements and uncertainty bounds. Promotion/rejection decisions and the evidence supporting them are appended to the audit ledger. No unverified outcomes may train or evaluate a model.

## V8 development sequence
1. Build and test the append-only verified-outcome learning ledger and model-comparison gate.
2. Define independent MELCHIOR, BALTHASAR and CASPER contracts and mockable adapters.
3. Add the V8 fusion/supervisor layer with explicit abstention for stale, missing or conflicting inputs.
4. Add replay/backtest and walk-forward validation, including data-leakage and provenance checks.
5. Integrate with the existing application only after research gates pass.

## Safety and promotion gates
- No live trading, production deployment, main-branch merge or spending is authorized by this work.
- No model promotion from in-sample or randomly shuffled evaluation.
- No learning from unresolved, unverified, duplicated or conflicting outcomes.
- Keep V7/V4 baselines and report accuracy, coverage, Brier/calibration and uncertainty separately.
- Coinbase candle inputs remain a proxy and must not be represented as official Polymarket settlement-index data.
