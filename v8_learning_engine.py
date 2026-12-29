"""V8 append-only learning ledger and chronological model promotion gate.

This module deliberately does not train models. It records auditable prediction and
verified-outcome events, scores probabilities, and evaluates candidate-vs-incumbent
predictions on paired chronological markets before a separate promotion decision.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _probability(value: Any) -> float:
    p = float(value)
    if not 0.0 <= p <= 1.0:
        raise ValueError("probability_up must be between 0 and 1")
    return p


class PredictionLedger:
    """Hash-chained JSONL event ledger; corrections are new events, never edits."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()

    def events(self) -> list[dict]:
        result = []
        previous = "0" * 64
        with self.path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                event = json.loads(line)
                supplied_hash = event.pop("event_hash", None)
                if event.get("previous_hash") != previous:
                    raise ValueError(f"Ledger chain mismatch at line {line_no}")
                expected = hashlib.sha256(_canonical(event).encode("utf-8")).hexdigest()
                if supplied_hash != expected:
                    raise ValueError(f"Ledger event hash mismatch at line {line_no}")
                event["event_hash"] = supplied_hash
                result.append(event)
                previous = supplied_hash
        return result

    def _append(self, event_type: str, data: dict) -> dict:
        current = self.events()
        previous = current[-1]["event_hash"] if current else "0" * 64
        body = {
            "sequence": len(current) + 1,
            "event_type": event_type,
            "previous_hash": previous,
            "data": data,
        }
        digest = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
        event = {**body, "event_hash": digest}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(_canonical(event) + "\n")
        return event

    def record_prediction(
        self, *, prediction_id: str, market_id: str, boundary_utc: str,
        issued_at_utc: str, horizon_minutes: int, model_name: str,
        model_version: str, probability_up: float, feature_provenance: str,
    ) -> dict:
        required = (prediction_id, market_id, boundary_utc, issued_at_utc,
                    model_name, model_version, feature_provenance)
        if any(not str(x).strip() for x in required):
            raise ValueError("Prediction identity, timestamps, model and provenance are required")
        if int(horizon_minutes) <= 0:
            raise ValueError("horizon_minutes must be positive")
        if any(e["event_type"] == "prediction_issued"
               and e["data"]["prediction_id"] == prediction_id for e in self.events()):
            raise ValueError(f"Duplicate prediction_id: {prediction_id}")
        return self._append("prediction_issued", {
            "prediction_id": str(prediction_id), "market_id": str(market_id),
            "boundary_utc": str(boundary_utc), "issued_at_utc": str(issued_at_utc),
            "horizon_minutes": int(horizon_minutes), "model_name": str(model_name),
            "model_version": str(model_version), "probability_up": _probability(probability_up),
            "feature_provenance": str(feature_provenance),
        })

    def verify_outcome(
        self, *, prediction_id: str, outcome: str, verified_at_utc: str,
        verification_source: str, source_reference: str,
    ) -> dict:
        outcome = str(outcome).upper()
        if outcome not in {"UP", "DOWN"}:
            raise ValueError("Only verified UP or DOWN outcomes are accepted")
        if not all(str(x).strip() for x in (prediction_id, verified_at_utc,
                                             verification_source, source_reference)):
            raise ValueError("Outcome verification requires timestamp, source and reference")
        events = self.events()
        issued = [e["data"] for e in events if e["event_type"] == "prediction_issued"
                  and e["data"]["prediction_id"] == prediction_id]
        if not issued:
            raise ValueError(f"Unknown prediction_id: {prediction_id}")
        verified = [e["data"] for e in events if e["event_type"] == "outcome_verified"
                    and e["data"]["prediction_id"] == prediction_id]
        if verified:
            if verified[-1]["outcome"] == outcome:
                raise ValueError("Outcome already verified; duplicate verification rejected")
            raise ValueError("Conflicting correction requires a separately reviewed correction event")
        return self._append("outcome_verified", {
            "prediction_id": str(prediction_id), "outcome": outcome,
            "verified_at_utc": str(verified_at_utc),
            "verification_source": str(verification_source),
            "source_reference": str(source_reference),
        })

    def resolved_predictions(self) -> list[dict]:
        events = self.events()
        predictions = {e["data"]["prediction_id"]: e["data"] for e in events
                       if e["event_type"] == "prediction_issued"}
        outcomes = {e["data"]["prediction_id"]: e["data"] for e in events
                    if e["event_type"] == "outcome_verified"}
        rows = []
        for prediction_id, prediction in predictions.items():
            outcome = outcomes.get(prediction_id)
            if outcome:
                row = {**prediction, **outcome}
                row["label"] = int(outcome["outcome"] == "UP")
                row["predicted_label"] = int(prediction["probability_up"] >= 0.5)
                row["correct"] = row["predicted_label"] == row["label"]
                row["probability_error"] = prediction["probability_up"] - row["label"]
                row["brier"] = row["probability_error"] ** 2
                rows.append(row)
        return sorted(rows, key=lambda x: (x["boundary_utc"], x["market_id"]))


def score_predictions(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No verified predictions to score")
    n = len(rows)
    brier = sum(r["brier"] for r in rows) / n
    eps = 1e-12
    log_loss = -sum(
        r["label"] * __import__("math").log(max(eps, min(1-eps, r["probability_up"])))
        + (1-r["label"]) * __import__("math").log(max(eps, min(1-eps, 1-r["probability_up"])))
        for r in rows
    ) / n
    bins = []
    ece = 0.0
    for index in range(10):
        lo, hi = index / 10, (index + 1) / 10
        group = [r for r in rows if lo <= r["probability_up"] < hi
                 or (index == 9 and r["probability_up"] == 1.0)]
        if group:
            confidence = sum(r["probability_up"] for r in group) / len(group)
            observed = sum(r["label"] for r in group) / len(group)
            ece += len(group) / n * abs(confidence - observed)
            bins.append({"lower": lo, "upper": hi, "count": len(group),
                         "mean_probability_up": confidence, "observed_up_rate": observed})
    return {
        "rows": n,
        "accuracy_pct": 100 * sum(r["correct"] for r in rows) / n,
        "brier_score": brier,
        "log_loss": log_loss,
        "ece_10_bins": ece,
        "reliability_bins": bins,
    }


def compare_champion(
    rows: list[dict], *, incumbent: str, candidate: str,
    min_pairs: int = 200, max_accuracy_drop_pp: float = 0.5,
    iterations: int = 2000, block_size: int = 20, seed: int = 20261229,
) -> dict:
    """Paired moving-block bootstrap; negative Brier delta favors candidate."""
    if min_pairs < 2 or block_size < 1 or iterations < 100:
        raise ValueError("Invalid comparison settings")
    paired = {}
    for row in rows:
        key = row["market_id"]
        paired.setdefault(key, {})[row["model_name"]] = row
    common = []
    for market_id, models in paired.items():
        if incumbent in models and candidate in models:
            a, b = models[incumbent], models[candidate]
            if a["label"] != b["label"]:
                raise ValueError(f"Conflicting verified outcomes for market {market_id}")
            common.append((a, b))
    common.sort(key=lambda pair: (pair[0]["boundary_utc"], pair[0]["market_id"]))
    n = len(common)
    if n < min_pairs:
        return {"eligible": False, "reason": "insufficient_paired_verified_markets",
                "paired_rows": n, "minimum_pairs": min_pairs}
    incumbent_rows = [x[0] for x in common]
    candidate_rows = [x[1] for x in common]
    a = score_predictions(incumbent_rows)
    b = score_predictions(candidate_rows)
    delta = b["brier_score"] - a["brier_score"]
    accuracy_delta = b["accuracy_pct"] - a["accuracy_pct"]

    import random
    rng = random.Random(seed)
    deltas = []
    starts = list(range(max(1, n - block_size + 1)))
    for _ in range(iterations):
        indices = []
        while len(indices) < n:
            start = rng.choice(starts)
            indices.extend(range(start, min(start + block_size, n)))
        ix = indices[:n]
        da = sum(incumbent_rows[i]["brier"] for i in ix) / n
        db = sum(candidate_rows[i]["brier"] for i in ix) / n
        deltas.append(db - da)
    deltas.sort()
    lower = deltas[int(0.025 * (iterations - 1))]
    upper = deltas[int(0.975 * (iterations - 1))]
    eligible = upper < 0 and accuracy_delta >= -max_accuracy_drop_pp
    return {
        "eligible": eligible,
        "decision": "PROMOTE_CANDIDATE" if eligible else "RETAIN_INCUMBENT",
        "paired_rows": n, "incumbent": incumbent, "candidate": candidate,
        "incumbent_metrics": a, "candidate_metrics": b,
        "brier_delta_candidate_minus_incumbent": delta,
        "paired_block_bootstrap_ci95": [lower, upper],
        "accuracy_delta_pp": accuracy_delta,
        "minimum_pairs": min_pairs, "bootstrap_iterations": iterations,
        "block_size_rows": block_size,
        "rule": "Promote only if the 95% paired block-bootstrap upper bound for candidate-minus-incumbent Brier is below zero and accuracy is not more than the allowed drop.",
    }
