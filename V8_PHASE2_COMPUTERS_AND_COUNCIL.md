# MAGI V8 Phase 2 — independent computers and council

This phase extends the V8 shared statistical foundation into three distinct
research systems. It remains research-only and isolated from `main`.

## MELCHIOR — technical intelligence
- Replays 300 completed one-minute candles before each five-minute boundary.
- When timestamps are present, requires agreement between independently
  analyzed 1m and fully closed 5m OHLCV layers.
- Exposes trend, momentum, volume, volatility and candle-pattern evidence.
- Directional scores and signal-strength values are heuristics, not probabilities.
- Multi-timeframe confirmation is a predeclared hypothesis; it still needs an
  ablation against the single-timeframe engine.

## BALTHASAR — quantitative intelligence
- Consumes the V8 meta-model output and aligned prequential V5 base forecasts.
- Uses forecast dispersion and base-model directional vote agreement as
  uncertainty checks; it does not average the base forecasts back into the
  meta output.
- Abstains when the meta direction conflicts with a majority of base forecasts,
  when dispersion is excessive, or when its raw score is weak.
- Meta-model output is explicitly not labeled as calibrated probability.

## CASPER — external intelligence
- Adds an append-only JSONL archive with per-venue observation timestamps.
- Current collector stores public Coinbase, Kraken, Gemini and Bitstamp spot
  ticker observations. These are spot proxies, not CF Benchmarks BRTI.
- Funding, open interest, news and macro values remain null until an actual
  source and timestamped ingestion path is implemented. Missing data is never
  imputed as neutral.
- Historical CASPER replay abstains when no fresh archive data exists at a
  contract boundary. The initial 90-day research run therefore cannot claim
  fully independent three-computer performance until external history exists.

## Independent scorecards and council
- Each computer is scored separately for directional accuracy, balanced
  accuracy, Wilson interval, coverage and abstentions.
- Brier score and log loss are emitted only for rows explicitly marked as
  calibrated probabilities. Current MAGI heuristic outputs are not.
- Council evaluation reports two-of-three and unanimous-only policies,
  disagreement rate and paired moving-block bootstrap lift versus the best
  individual computer.
- Consensus is diagnostic only. No trade authorization, execution, or live
  trading behavior is implemented here.

## Research safeguards
- All predictions are aligned to the same resolved five-minute boundaries.
- MELCHIOR uses only completed candles before the boundary.
- BALTHASAR consumes prequential base-model forecasts and the V8 meta output.
- CASPER requires timestamped, fresh external observations; stale or missing
  sources do not create directional votes.
- Coinbase OHLCV and exchange spot prices are proxies and may differ from
  Polymarket's settlement oracle/index.
- Overlapping five-minute contracts induce serial dependence; the moving-block
  bootstrap is descriptive and not a substitute for independent forward-time
  replication.
- Accuracy, coverage, calibration and profitability are separate concepts.
  No profitability claim is made without execution prices, fills, fees, spread
  and slippage.

## Next research gates
1. Complete full workflow tests and 90-day replay.
2. Build CASPER external history prospectively and source additional funding,
   open-interest, news and macro observations with explicit timestamps.
3. Run MELCHIOR single-vs-multi-timeframe ablations.
4. Run BALTHASAR stacker vs strongest-base and equal-weight baselines across
   rolling-origin folds and independent forward time.
5. Compare council policies at matched coverage and with paired block-aware
   uncertainty intervals.
6. Only after these gates should a V9 supervisor be considered.
