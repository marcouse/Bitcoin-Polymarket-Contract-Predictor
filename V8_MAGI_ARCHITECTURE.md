# V8 MAGI tri-computer architecture

V8 includes the leakage-aware meta-model as shared statistical infrastructure and three distinct evidence computers.

## Shared foundation
- V5 prequential base-model predictions.
- V8 regularized meta-model.
- Explicit separation of raw model scores from calibrated probabilities.
- Chronological evaluation, uncertainty reporting and historical scorecards.
- Common opinion contract: direction, score, confidence, abstention, evidence and caveats.

## MELCHIOR — technical intelligence
Fast, decisive and observant. Reads OHLCV structure, trend, momentum, volume, volatility, reversal and candle-pattern evidence using the existing technical engines. Its scores are directional heuristics, not probabilities.

## BALTHASAR — quantitative intelligence
Skeptical and analytical. Uses the V8 meta-model and individual base-model outputs, measures forecast dispersion and reports historical metrics. It does not double-count base forecasts by averaging them back into the meta-model. Raw model outputs are not presented as calibrated probabilities.

## CASPER — macro and external intelligence
Curious and context-sensitive. Accepts explicit cross-exchange, funding, open-interest, news-sentiment and macro-event observations. It never invents missing inputs. A directional opinion requires at least two usable directional signal families; open interest alone is not directional.

## V8 council
A diagnostic council requires all three opinions. It reports provisional consensus, disagreement or insufficient votes. It is not a trade authorization. Learned supervisory weighting and final decision policy are reserved for V9.

## Validation and limitations
- Unit tests cover input validation, abstention, opinion contracts and council disagreement.
- Full backtest workflow evaluates the meta-model separately from the three computer wrappers.
- Computer-level predictive claims require separate historical replay using point-in-time data for each computer's evidence domain.
- CASPER requires historical external-data archives before credible backtesting; live snapshots alone cannot support historical performance claims.
- Coinbase OHLCV is an exchange proxy, not the official Polymarket settlement index.
- No trading fills, fees, spread, slippage or profitability claims are modeled.
- No live trading, production app changes, main-branch changes or deployment are authorized by this phase.
