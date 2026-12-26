"""Descriptive market-regime and momentum context for BTC OHLCV.

This module does not produce probabilities or trade instructions. It is an
additive diagnostic layer; the existing ensemble remains unchanged until
chronological out-of-sample evaluation demonstrates incremental value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def analyze_market_context(df: pd.DataFrame) -> dict:
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")
    data = df[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    if len(data) < 55:
        raise ValueError("At least 55 valid OHLCV candles are required.")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("OHLCV values must be finite.")
    if (data[["open", "high", "low", "close"]] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume cannot be negative.")
    if (data["high"] < data[["open", "close"]].max(axis=1)).any() or (
        data["low"] > data[["open", "close"]].min(axis=1)
    ).any():
        raise ValueError("Each candle must contain its open and close within its high/low range.")

    close, high, low = data["close"], data["high"], data["low"]
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    slope_pct = float((ema21.iloc[-1] / ema21.iloc[-6] - 1) * 100)
    alignment = "BULLISH" if ema21.iloc[-1] > ema50.iloc[-1] else (
        "BEARISH" if ema21.iloc[-1] < ema50.iloc[-1] else "FLAT"
    )

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    atr_pct = atr / close * 100
    recent_atr = atr_pct.tail(120)
    current_atr_pct = float(atr_pct.iloc[-1])
    vol_rank = float((recent_atr < current_atr_pct).mean()
                     + 0.5 * (recent_atr == current_atr_pct).mean())

    # Kaufman-style efficiency ratio: net displacement / total path length.
    changes = close.diff().abs()
    path = float(changes.tail(20).sum())
    displacement = float(abs(close.iloc[-1] - close.iloc[-21]))
    efficiency = displacement / path if path > 1e-12 else 0.0

    if vol_rank >= 0.80:
        volatility = "HIGH"
    elif vol_rank <= 0.20:
        volatility = "LOW"
    else:
        volatility = "NORMAL"

    if abs(slope_pct) < 0.015 or efficiency < 0.18:
        regime = "RANGE"
    elif alignment == "BULLISH" and slope_pct > 0:
        regime = "BULL_TREND"
    elif alignment == "BEARISH" and slope_pct < 0:
        regime = "BEAR_TREND"
    else:
        regime = "TRANSITION"

    # Candle returns are expressed in basis points. These are minute-candle
    # measures when the input is 1m OHLCV, not second-level tick velocity.
    returns = close.pct_change() * 10_000
    roc_1 = float(returns.iloc[-1])
    roc_3 = float((close.iloc[-1] / close.iloc[-4] - 1) * 10_000)
    roc_5 = float((close.iloc[-1] / close.iloc[-6] - 1) * 10_000)
    previous_roc_1 = float(returns.iloc[-2])
    acceleration = roc_1 - previous_roc_1

    if roc_1 > 0 and acceleration > 0:
        momentum_state = "UPSIDE_ACCELERATING"
    elif roc_1 < 0 and acceleration < 0:
        momentum_state = "DOWNSIDE_ACCELERATING"
    elif roc_1 > 0:
        momentum_state = "UPSIDE_SLOWING_OR_STEADY"
    elif roc_1 < 0:
        momentum_state = "DOWNSIDE_SLOWING_OR_STEADY"
    else:
        momentum_state = "FLAT"

    # Risk context is deliberately non-directional and must not be read as a
    # probability. Downstream consumers may use it to demand more confirmation.
    confirmation = "STRICT" if volatility == "HIGH" else (
        "CAUTIOUS" if regime in {"RANGE", "TRANSITION"} else "STANDARD"
    )
    return {
        "regime": regime,
        "trend_alignment": alignment,
        "ema21_slope_pct_5": round(slope_pct, 5),
        "efficiency_ratio_20": round(efficiency, 4),
        "volatility_regime": volatility,
        "volatility_percentile": round(vol_rank, 4),
        "atr_pct": round(current_atr_pct, 5),
        "roc_1_candle_bps": round(roc_1, 4),
        "roc_3_candles_bps": round(roc_3, 4),
        "roc_5_candles_bps": round(roc_5, 4),
        "momentum_acceleration_bps": round(acceleration, 4),
        "momentum_state": momentum_state,
        "confirmation_mode": confirmation,
        "is_probability": False,
    }
