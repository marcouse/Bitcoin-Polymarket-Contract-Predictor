"""Leakage-resistant adaptive logistic model for BTC 5-minute research.

The model consumes features available at a contract boundary and learns only
from outcomes that have already completed. It is an experimental research
component, not a production signal or a probability guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "return_1m_bps", "return_3m_bps", "return_5m_bps", "return_10m_bps",
    "return_20m_bps", "ema9_21_pct", "ema21_50_pct", "ema21_slope_pct",
    "rsi_14", "macd_atr", "atr_pct", "relative_volume",
    "body_to_range", "range_position_20", "efficiency_20",
]


def extract_features(history: pd.DataFrame) -> dict[str, float]:
    """Extract a fixed, finite feature vector from completed 1m OHLCV bars."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")
    d = history[["open", "high", "low", "close", "volume"]].astype(float).dropna()
    if len(d) < 60 or not np.isfinite(d.to_numpy()).all():
        raise ValueError("At least 60 finite completed candles are required.")
    o, h, l, c, v = (d[k] for k in ("open", "high", "low", "close", "volume"))
    if (d[["open", "high", "low", "close"]] <= 0).any().any() or (v < 0).any():
        raise ValueError("Prices must be positive and volume non-negative.")
    if (h < d[["open", "close"]].max(axis=1)).any() or (l > d[["open", "close"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC candle range.")
    ema9, ema21, ema50 = (c.ewm(span=n, adjust=False).mean() for n in (9, 21, 50))
    delta = c.diff()
    gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gains / losses.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).mask((losses == 0) & (gains > 0), 100).fillna(50)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    prev = c.shift(1)
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    prior_high, prior_low = float(h.iloc[-21:-1].max()), float(l.iloc[-21:-1].min())
    span = prior_high - prior_low
    path = float(c.diff().abs().tail(20).sum())
    features = {
        "return_1m_bps": float((c.iloc[-1] / c.iloc[-2] - 1) * 10000),
        "return_3m_bps": float((c.iloc[-1] / c.iloc[-4] - 1) * 10000),
        "return_5m_bps": float((c.iloc[-1] / c.iloc[-6] - 1) * 10000),
        "return_10m_bps": float((c.iloc[-1] / c.iloc[-11] - 1) * 10000),
        "return_20m_bps": float((c.iloc[-1] / c.iloc[-21] - 1) * 10000),
        "ema9_21_pct": float((ema9.iloc[-1] / ema21.iloc[-1] - 1) * 100),
        "ema21_50_pct": float((ema21.iloc[-1] / ema50.iloc[-1] - 1) * 100),
        "ema21_slope_pct": float((ema21.iloc[-1] / ema21.iloc[-6] - 1) * 100),
        "rsi_14": float(rsi.iloc[-1]),
        "macd_atr": float((macd.iloc[-1] - signal.iloc[-1]) / max(float(atr.iloc[-1]), 1e-12)),
        "atr_pct": float(atr.iloc[-1] / c.iloc[-1] * 100),
        "relative_volume": float(v.iloc[-1] / max(float(v.tail(30).mean()), 1e-12)),
        "body_to_range": float((c.iloc[-1] - o.iloc[-1]) / max(float(h.iloc[-1] - l.iloc[-1]), 1e-12)),
        "range_position_20": float((c.iloc[-1] - prior_low) / span) if span > 1e-12 else 0.5,
        "efficiency_20": float(abs(c.iloc[-1] - c.iloc[-21]) / path) if path > 1e-12 else 0.0,
    }
    if not np.isfinite(list(features.values())).all():
        raise ValueError("Feature extraction produced non-finite values.")
    return features


@dataclass
class AdaptiveLogisticModel:
    """Standardized L2-regularized logistic regression trained by batch GD."""
    learning_rate: float = 0.08
    epochs: int = 500
    l2: float = 0.01
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    weights_: np.ndarray | None = None
    bias_: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -35, 35)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "AdaptiveLogisticModel":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 2 or len(x) != len(y) or len(y) < 2:
            raise ValueError("Training data must be a 2D feature matrix with at least two labels.")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not set(np.unique(y)).issubset({0.0, 1.0}):
            raise ValueError("Training data must be finite binary observations.")
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        z = np.clip((x - self.mean_) / self.scale_, -10, 10)
        self.weights_ = np.zeros(z.shape[1], dtype=float)
        self.bias_ = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(z @ self.weights_ + self.bias_)
            error = p - y
            self.weights_ -= self.learning_rate * ((z.T @ error) / len(y) + self.l2 * self.weights_)
            self.bias_ -= self.learning_rate * float(error.mean())
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        z = np.clip((x - self.mean_) / self.scale_, -10, 10)
        p = self._sigmoid(z @ self.weights_ + self.bias_)
        return np.column_stack([1.0 - p, p])


def run_walk_forward_learning(
    rows: pd.DataFrame, min_train: int = 500, retrain_every: int = 100,
    threshold: float = 0.55, test_fraction: float = 0.5,
) -> tuple[dict, pd.DataFrame]:
    """Train on the first chronological block, then adapt only from matured prior outcomes in the untouched forward block."""
    required = set(FEATURE_COLUMNS) | {"outcome", "boundary_utc"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Missing learning columns: {', '.join(sorted(missing))}")
    if min_train < 100 or retrain_every < 1 or not 0.5 < threshold < 1 or not 0 < test_fraction < 1:
        raise ValueError("Invalid training size, retrain interval, threshold, or test fraction.")
    data = rows.copy().reset_index(drop=True)
    x = data[FEATURE_COLUMNS].astype(float).to_numpy()
    y = (data["outcome"].astype(str).to_numpy() == "UP").astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Learning feature matrix contains non-finite values.")
    test_start = max(min_train, int(len(data) * (1.0 - test_fraction)))
    if test_start >= len(data) - 1:
        raise ValueError("Not enough rows remain for a forward test after the training period.")
    output = []
    model = None
    last_fit = -1
    for i in range(test_start, len(data)):
        if model is None or i - last_fit >= retrain_every:
            model = AdaptiveLogisticModel().fit(x[:i], y[:i])
            last_fit = i
        p_up = float(model.predict_proba(x[i])[0, 1])
        decision = "UP" if p_up >= threshold else "DOWN" if p_up <= 1 - threshold else "NO TRADE"
        output.append({
            "row_index": i, "boundary_utc": data.iloc[i]["boundary_utc"],
            "outcome": "UP" if y[i] == 1 else "DOWN",
            "probability_up": p_up, "probability_down": 1 - p_up,
            "decision": decision, "model_training_rows": i,
            "max_training_label_index": i - 1,
        })
    scored = pd.DataFrame(output)
    if scored.empty:
        raise ValueError(f"Need more than {min_train} valid observations for walk-forward evaluation.")
    trades = scored[scored["decision"].isin(["UP", "DOWN"])]
    correct = int((trades["decision"] == trades["outcome"]).sum())
    n = len(trades)
    brier = float(np.mean((scored["probability_up"] - (scored["outcome"] == "UP").astype(float)) ** 2))
    logp = np.clip(scored["probability_up"].to_numpy(), 1e-9, 1 - 1e-9)
    labels = (scored["outcome"].to_numpy() == "UP").astype(float)
    log_loss = float(-np.mean(labels * np.log(logp) + (1 - labels) * np.log(1 - logp)))
    report = {
        "method": "expanding-window chronological walk-forward logistic regression",
        "feature_columns": FEATURE_COLUMNS,
        "training_policy": "Only labels strictly earlier than each prediction are used; refit every configured interval.",
        "initial_training_rows": int(test_start), "test_start_row": int(test_start),
        "test_fraction": test_fraction,
        "training_policy_detail": "Initial fit uses only the chronological pre-test block. During the forward test, the model refits every configured interval using only outcomes completed before the current prediction; no future labels are used.",
        "minimum_training_rows": min_train, "retrain_every": retrain_every,
        "confidence_threshold": threshold,
        "evaluated_rows": int(len(scored)), "signals": int(n),
        "coverage_pct": round(n / len(scored) * 100, 2),
        "accuracy_pct": round(correct / n * 100, 2) if n else None,
        "correct": correct, "brier_score": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "mean_predicted_up_probability": round(float(scored["probability_up"].mean()), 6),
        "observed_up_rate": round(float(labels.mean()), 6),
    }
    return report, scored
