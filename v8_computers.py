"""V8 MAGI tri-computer architecture.

Each computer has a distinct evidence domain and emits the same auditable
prediction contract. Scores are not calibrated probabilities unless explicitly
validated as such. Missing external evidence is never fabricated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_engines import analyze_engines, analyze_multi_timeframe


@dataclass
class MagiOpinion:
    computer: str
    niche: str
    personality: str
    direction: str
    score: float
    confidence: float
    probability_up: float | None
    is_probability: bool
    abstain: bool
    evidence: list[str]
    caveats: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _direction(score: float, threshold: float) -> str:
    return "UP" if score >= threshold else "DOWN" if score <= -threshold else "NO TRADE"


def melchior_technical(df: pd.DataFrame, now=None) -> MagiOpinion:
    """MELCHIOR: fast technical reader with closed 1m/5m confirmation when available."""
    fast = analyze_engines(df)
    result = fast
    timeframe_note = "Single-timeframe mode (timestamped candles unavailable)."
    if "timestamp" in df.columns:
        layers = analyze_multi_timeframe(df, now=now)
        result = layers["combined"]
        timeframe_note = (
            f"1m={layers['1m']['decision']} ({layers['1m']['ensemble_score']:.1f}); "
            f"closed 5m={layers['5m']['decision']} ({layers['5m']['ensemble_score']:.1f}); "
            f"alignment={result['alignment']}."
        )
    score = float(result["ensemble_score"])
    disagreement = bool(result["disagreement"])
    strength = float(result["signal_strength"])
    abstain = result["decision"] == "NO TRADE" or strength < 22
    direction = "NO TRADE" if abstain else result["decision"]
    evidence = [
        f"Technical ensemble score: {score:.1f}/100",
        f"Signal strength heuristic: {strength:.1f}/100 (not a probability)",
        timeframe_note,
        f"Fast volatility regime: {fast['volatility_regime']}",
        f"Fast RSI: {fast['rsi']:.1f}; relative volume: {fast['relative_volume']:.2f}x",
    ]
    caveats = [
        "Uses exchange OHLCV; exchange volume is not order-book liquidity.",
        "Liquidity sweep is a candle-wick proxy, not observed institutional flow.",
        "Directional score is not a calibrated win probability.",
        "Multi-timeframe confirmation is a heuristic pending independent ablation.",
    ]
    if disagreement:
        caveats.append("Technical sub-engines or timeframes disagree; conviction is reduced.")
    return MagiOpinion(
        "MELCHIOR", "Technical and price-action intelligence",
        "Decisive, observant, fast", direction, round(score, 2),
        round(strength, 2), None, False, abstain, evidence, caveats,
    )


def balthasar_quantitative(
    model_probabilities: dict[str, float],
    meta_probability_up: float | None = None,
    historical_metrics: dict[str, dict[str, float]] | None = None,
) -> MagiOpinion:
    """BALTHASAR: statistical challenger using V8 meta-model and base forecasts.

    Meta output is treated as a raw model score unless external calibration
    validation is explicitly established. Historical metrics are diagnostic
    inputs and do not silently become future guarantees.
    """
    if not model_probabilities:
        raise ValueError("At least one base-model probability is required.")
    values = np.asarray(list(model_probabilities.values()), dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("All model probabilities must be finite and in [0, 1].")
    if meta_probability_up is not None and (
        not np.isfinite(meta_probability_up) or not 0 <= meta_probability_up <= 1
    ):
        raise ValueError("Meta-model probability must be in [0, 1].")

    # The meta-model is the primary statistical estimate when supplied.
    # Base-model dispersion is used as an uncertainty penalty, not averaged
    # back into the meta output (which would double-count its own inputs).
    center = float(meta_probability_up if meta_probability_up is not None else np.mean(values))
    dispersion = float(np.std(values, ddof=0)) if len(values) > 1 else 0.0
    direction_score = (center - 0.5) * 200
    agreement = 1.0 - min(1.0, dispersion / 0.25)
    base_direction = values >= 0.5
    meta_direction = center >= 0.5
    vote_agreement = float(np.mean(base_direction == meta_direction))
    confidence = abs(direction_score) * (0.45 + 0.35 * agreement + 0.20 * vote_agreement)

    caveats = [
        "Raw model output is not a calibrated probability unless calibration is independently validated.",
        "Base models share data and features, so agreement is not independent confirmation.",
        "Historical metrics describe past samples and do not guarantee future performance.",
    ]
    metric_notes = []
    if historical_metrics:
        for name, metrics in historical_metrics.items():
            if "brier_score" in metrics:
                metric_notes.append(f"{name} historical Brier: {float(metrics['brier_score']):.4f}")
    if dispersion >= 0.12:
        caveats.append("High disagreement among base-model forecasts.")
    if vote_agreement < 0.60:
        caveats.append("Meta-model direction conflicts with a majority of base-model forecasts.")
    abstain = abs(direction_score) < 8 or confidence < 12 or dispersion >= 0.20 or vote_agreement < 0.60
    direction = "NO TRADE" if abstain else _direction(direction_score, 8)
    evidence = [
        f"Statistical center: {center:.4f} (raw model score)",
        f"Base-model dispersion: {dispersion:.4f}",
        f"Base-model dispersion agreement factor: {agreement:.2f}",
        f"Base-model directional vote agreement with meta output: {vote_agreement:.2f}",
        f"Models represented: {len(values)}",
        *metric_notes,
    ]
    return MagiOpinion(
        "BALTHASAR", "Quantitative and statistical intelligence",
        "Skeptical, analytical, evidence-driven", direction,
        round(direction_score, 2), round(confidence, 2), round(center, 6),
        False, abstain, evidence, caveats,
    )


def casper_external(
    signals: dict[str, Any],
) -> MagiOpinion:
    """CASPER: macro/external context from explicitly supplied observations.

    Accepted optional keys:
      cross_exchange_returns_bps: {venue: return_bps}
      funding_rate_bps: float
      open_interest_change_pct: float
      news_sentiment: float in [-1, 1]
      macro_event_risk: float in [0, 1]

    No external field is inferred when absent. At least two usable directional
    signal families are required for a directional opinion.
    """
    if not isinstance(signals, dict):
        raise ValueError("signals must be a dictionary.")
    components: list[tuple[str, float, float]] = []
    evidence: list[str] = []
    caveats: list[str] = []

    returns = signals.get("cross_exchange_returns_bps")
    if returns is not None:
        if not isinstance(returns, dict) or not returns:
            raise ValueError("cross_exchange_returns_bps must be a non-empty mapping.")
        vals = np.asarray(list(returns.values()), dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError("Cross-exchange returns must be finite.")
        median = float(np.median(vals))
        components.append(("Cross-exchange price direction", _clip(median / 15), 0.35))
        spread = float(np.max(vals) - np.min(vals))
        evidence.append(f"Cross-exchange median return: {median:.2f} bps; venue spread: {spread:.2f} bps")
        if spread > 20:
            caveats.append("Cross-exchange dispersion is elevated; spot prices may be temporarily fragmented.")

    if "funding_rate_bps" in signals:
        funding = float(signals["funding_rate_bps"])
        if not np.isfinite(funding):
            raise ValueError("funding_rate_bps must be finite.")
        # Funding is contrarian context, not a direct price forecast.
        components.append(("Funding positioning", _clip(-funding / 12), 0.20))
        evidence.append(f"Funding rate: {funding:.2f} bps (contrarian positioning input)")

    if "open_interest_change_pct" in signals:
        oi = float(signals["open_interest_change_pct"])
        if not np.isfinite(oi):
            raise ValueError("open_interest_change_pct must be finite.")
        # OI change alone has no direction; only a small confirmation of
        # cross-exchange direction is possible, so do not score it independently.
        evidence.append(f"Open-interest change: {oi:.2f}% (context only; direction ambiguous)")
        caveats.append("Open-interest change is not directional without price/position-side context.")

    if "news_sentiment" in signals:
        sentiment = float(signals["news_sentiment"])
        if not np.isfinite(sentiment) or not -1 <= sentiment <= 1:
            raise ValueError("news_sentiment must be in [-1, 1].")
        components.append(("News sentiment", sentiment, 0.30))
        evidence.append(f"Supplied news sentiment: {sentiment:.2f} on [-1, 1] scale")
        caveats.append("News sentiment quality depends on source coverage, freshness and scoring methodology.")

    event_risk = signals.get("macro_event_risk")
    if event_risk is not None:
        event_risk = float(event_risk)
        if not np.isfinite(event_risk) or not 0 <= event_risk <= 1:
            raise ValueError("macro_event_risk must be in [0, 1].")
        evidence.append(f"Macro event-risk flag: {event_risk:.2f}")
        if event_risk >= 0.70:
            caveats.append("Elevated macro event risk; directional signals should be treated cautiously.")

    if len(components) < 2:
        missing = ["cross_exchange_returns_bps", "funding_rate_bps", "news_sentiment"]
        missing = [name for name in missing if name not in signals]
        evidence.append("Insufficient independent directional signal families.")
        evidence.append("Missing inputs: " + (", ".join(missing) if missing else "not enough usable families"))
        return MagiOpinion(
            "CASPER", "Macro, news and external-market intelligence",
            "Curious, broad, context-sensitive", "NO TRADE", 0.0, 0.0,
            None, False, True, evidence,
            caveats + ["External data coverage is incomplete; no directional opinion is issued."],
        )

    total_weight = sum(weight for _, _, weight in components)
    score = 100 * sum(value * weight for _, value, weight in components) / total_weight
    event_penalty = 1.0 - 0.55 * float(event_risk or 0.0)
    confidence = abs(score) * event_penalty
    if event_risk is not None and event_risk >= 0.90:
        confidence *= 0.5
    abstain = abs(score) < 12 or confidence < 10 or (event_risk is not None and event_risk >= 0.95)
    direction = "NO TRADE" if abstain else _direction(score, 12)
    return MagiOpinion(
        "CASPER", "Macro, news and external-market intelligence",
        "Curious, broad, context-sensitive", direction, round(score, 2),
        round(confidence, 2), None, False, abstain, evidence, caveats,
    )


def magi_council(opinions: list[MagiOpinion]) -> dict[str, Any]:
    """Summarize independent opinions without silently overriding disagreement.

    This is a diagnostic council output, not the V9 supervisor or a trade
    authorization. V9 will own learned weighting and final abstention policy.
    """
    by_name = {op.computer: op for op in opinions}
    required = {"MELCHIOR", "BALTHASAR", "CASPER"}
    if set(by_name) != required or len(opinions) != 3:
        raise ValueError("Council requires exactly one opinion from each MAGI computer.")
    active = [op for op in opinions if not op.abstain and op.direction in {"UP", "DOWN"}]
    directions = {op.direction for op in active}
    if len(active) < 2:
        decision = "NO TRADE"
        status = "INSUFFICIENT_VOTES"
    elif len(directions) > 1:
        decision = "NO TRADE"
        status = "DISAGREEMENT"
    else:
        decision = active[0].direction
        status = "PROVISIONAL_CONSENSUS"
    return {
        "decision": decision,
        "status": status,
        "active_computers": [op.computer for op in active],
        "abstaining_computers": [op.computer for op in opinions if op.abstain],
        "opinions": {op.computer: op.to_dict() for op in opinions},
        "is_trade_authorization": False,
        "note": "V8 council is diagnostic. V9 will implement supervisory weighting and final policy.",
    }
