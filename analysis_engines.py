"""Independent, explainable BTC technical analysis engines.

All scores are directional context from exchange OHLCV candles, not probabilities
and not official Polymarket/BRTI settlement data. Volume is exchange-reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _side(score: float, threshold: float = 18.0) -> str:
    return "UP" if score >= threshold else "DOWN" if score <= -threshold else "NEUTRAL"


def _compare(a: float, b: float) -> float:
    """Return a neutral value for equal indicators instead of biasing down."""
    return 1.0 if a > b else -1.0 if a < b else 0.0


def analyze_engines(df: pd.DataFrame) -> dict:
    """Return engine scores (-100..100), notes, and a conservative ensemble."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")
    data = df[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    if len(data) < 55:
        raise ValueError("At least 55 valid OHLCV candles are required.")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite.")
    price_columns = ["open", "high", "low", "close"]
    if (data[price_columns] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume cannot be negative.")
    candle_high = data[["open", "close"]].max(axis=1)
    candle_low = data[["open", "close"]].min(axis=1)
    if (data["high"] < candle_high).any() or (data["low"] > candle_low).any():
        raise ValueError("Each candle must contain its open and close within its high/low range.")

    o, h, l, c, v = (data[k] for k in ("open", "high", "low", "close", "volume"))
    prev = c.shift(1)
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gains / losses.replace(0, float("nan"))
    rsi = 100 - 100 / (1 + rs)
    # No losses with positive gains means RSI 100, not a neutral fallback.
    rsi = rsi.mask((losses == 0) & (gains > 0), 100.0).fillna(50.0)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    last = -1

    # Trend: EMA alignment and recent EMA21 slope.
    trend = 0.45 * _compare(float(ema9.iloc[last]), float(ema21.iloc[last]))
    trend += 0.35 * _compare(float(ema21.iloc[last]), float(ema50.iloc[last]))
    slope = (ema21.iloc[-1] / ema21.iloc[-6] - 1) * 100 if ema21.iloc[-6] else 0
    trend += 0.20 * _clip(slope / 0.12)

    # Momentum: RSI position, MACD histogram and five-candle rate of change.
    roc5 = (c.iloc[-1] / c.iloc[-6] - 1) * 100
    mom = 0.40 * _clip((rsi.iloc[-1] - 50) / 18)
    mom += 0.35 * _clip((macd.iloc[-1] - macd_signal.iloc[-1]) / max(float(atr.iloc[-1]), 1e-9) * 8)
    mom += 0.25 * _clip(roc5 / 0.25)

    # Volume: relative volume plus signed candle body. No order-book inference.
    vol_avg = float(v.rolling(30).mean().iloc[-1])
    rel_vol = float(v.iloc[-1] / vol_avg) if vol_avg > 0 else 1.0
    body = (c.iloc[-1] - o.iloc[-1]) / max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    volume_score = 100 * _clip(body * min(rel_vol / 2, 1.5))

    # Volatility is a regime/quality engine; it intentionally contributes no direction.
    atr_pct = float(atr.iloc[-1] / c.iloc[-1] * 100)
    atr_series = (atr / c * 100).dropna().tail(120)
    if len(atr_series):
        # Mid-rank ties so a constant-volatility or flat series is not mislabeled HIGH.
        vol_rank = float((atr_series < atr_pct).mean() + 0.5 * (atr_series == atr_pct).mean())
    else:
        vol_rank = 0.5
    volatility_regime = "HIGH" if vol_rank >= 0.80 else "LOW" if vol_rank <= 0.20 else "NORMAL"

    # Support/resistance: position in the preceding 20-candle range and breakout.
    prior_high = float(h.iloc[-21:-1].max())
    prior_low = float(l.iloc[-21:-1].min())
    raw_span = prior_high - prior_low
    if raw_span <= 1e-12:
        range_pos = 0.5
        sr = 0.0
    else:
        range_pos = (float(c.iloc[-1]) - prior_low) / raw_span
        sr = 0.65 * _clip((range_pos - 0.5) * 2)
        sr += 0.35 * (1 if c.iloc[-1] > prior_high else -1 if c.iloc[-1] < prior_low else 0)

    # Reversal: extreme RSI plus rejection wick against the latest candle.
    candle_range = max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
    upper_wick = (h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])) / candle_range
    lower_wick = (min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]) / candle_range
    reversal = 0.0
    if rsi.iloc[-1] >= 72:
        reversal -= 0.55
    elif rsi.iloc[-1] <= 28:
        reversal += 0.55
    reversal += 0.45 * _clip(float(lower_wick - upper_wick) * 2)

    # Simple, deterministic candle pattern and sweep-style wick proxies.
    prev_open, prev_close = float(o.iloc[-2]), float(c.iloc[-2])
    engulf = 0.0
    if c.iloc[-1] > o.iloc[-1] and c.iloc[-2] < o.iloc[-2] and c.iloc[-1] >= prev_open and o.iloc[-1] <= prev_close:
        engulf = 1.0
    elif c.iloc[-1] < o.iloc[-1] and c.iloc[-2] > o.iloc[-2] and c.iloc[-1] <= prev_open and o.iloc[-1] >= prev_close:
        engulf = -1.0
    pattern = 0.70 * engulf + 0.30 * _clip(roc5 / 0.30)

    prior_floor = float(l.iloc[-21:-1].min())
    prior_ceiling = float(h.iloc[-21:-1].max())
    sweep = 0.0
    if float(l.iloc[-1]) < prior_floor and float(c.iloc[-1]) > prior_floor:
        sweep = 1.0
    elif float(h.iloc[-1]) > prior_ceiling and float(c.iloc[-1]) < prior_ceiling:
        sweep = -1.0

    scores = {
        "Trend": round(100 * _clip(trend), 1),
        "Momentum": round(100 * _clip(mom), 1),
        "Volume": round(volume_score, 1),
        "Volatility": 0.0,
        "Support / resistance": round(100 * _clip(sr), 1),
        "Reversal": round(100 * _clip(reversal), 1),
        "Pattern": round(100 * _clip(pattern), 1),
        "Liquidity sweep proxy": round(100 * _clip(sweep), 1),
    }
    weights = {
        "Trend": 0.22, "Momentum": 0.22, "Volume": 0.16,
        "Volatility": 0.00, "Support / resistance": 0.14,
        "Reversal": 0.10, "Pattern": 0.08,
        "Liquidity sweep proxy": 0.08,
    }
    ensemble = sum(scores[name] * weight for name, weight in weights.items())
    active = [scores[name] for name, weight in weights.items() if weight > 0]
    disagreement = (sum(1 for x in active if x >= 18) > 0 and sum(1 for x in active if x <= -18) > 0)
    # This is a signal-strength heuristic, not a calibrated probability.
    agreement = sum(1 for x in active if (x >= 0) == (ensemble >= 0)) / max(len(active), 1)
    strength = abs(ensemble) * (0.65 + 0.35 * agreement)
    if disagreement:
        strength *= 0.75
    if volatility_regime == "HIGH":
        strength *= 0.90
    decision = _side(ensemble)
    if disagreement and abs(ensemble) < 32:
        decision = "NO TRADE"
    elif strength < 22:
        decision = "NO TRADE"

    rows = []
    descriptions = {
        "Trend": "EMA alignment and slope",
        "Momentum": "RSI, MACD histogram and rate of change",
        "Volume": f"Relative exchange volume {rel_vol:.2f}x; signed candle pressure",
        "Volatility": f"{volatility_regime} ATR regime (percentile {vol_rank:.0%}); non-directional",
        "Support / resistance": "Recent range position and breakout check",
        "Reversal": "RSI extremes and rejection-wick proxy",
        "Pattern": "Engulfing candle and short-term price impulse",
        "Liquidity sweep proxy": "Wick-through-and-reclaim proxy; not order-book liquidity",
    }
    for name, value in scores.items():
        rows.append({"Engine": name, "Score": value, "Signal": _side(value), "What it measures": descriptions[name]})
    return {
        "engines": rows, "scores": scores, "ensemble_score": round(ensemble, 1),
        "signal_strength": round(strength, 1), "decision": decision,
        "disagreement": disagreement, "volatility_regime": volatility_regime,
        "atr_pct": round(atr_pct, 4), "relative_volume": round(rel_vol, 3),
        "rsi": round(float(rsi.iloc[-1]), 2), "roc5_pct": round(float(roc5), 4),
        "is_probability": False,
    }
