import tempfile
import unittest
from pathlib import Path

from v8_learning_engine import PredictionLedger, score_predictions, compare_champion


class V8LearningEngineTests(unittest.TestCase):
    def _ledger(self, path):
        ledger = PredictionLedger(path)
        for i in range(12):
            boundary = f"2026-01-01T00:{i:02d}:00Z"
            for model, p in (("incumbent", 0.7 if i % 2 == 0 else 0.3),
                             ("candidate", 0.9 if i % 2 == 0 else 0.1)):
                pid = f"{model}-{i}"
                ledger.record_prediction(
                    prediction_id=pid, market_id=f"m-{i}", boundary_utc=boundary,
                    issued_at_utc=boundary, horizon_minutes=5, model_name=model,
                    model_version="1", probability_up=p, feature_provenance="sha256:features",
                )
                ledger.verify_outcome(
                    prediction_id=pid, outcome="UP" if i % 2 == 0 else "DOWN",
                    verified_at_utc=f"2026-01-01T00:{i:01d}:05Z",
                    verification_source="test-fixture", source_reference=f"fixture-{i}",
                )
        return ledger

    def test_only_verified_predictions_are_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = PredictionLedger(Path(tmp) / "events.jsonl")
            ledger.record_prediction(
                prediction_id="p1", market_id="m1", boundary_utc="2026-01-01T00:00:00Z",
                issued_at_utc="2026-01-01T00:00:00Z", horizon_minutes=5,
                model_name="model", model_version="v1", probability_up=0.8,
                feature_provenance="feature-hash",
            )
            self.assertEqual(ledger.resolved_predictions(), [])
            ledger.verify_outcome(prediction_id="p1", outcome="UP",
                verified_at_utc="2026-01-01T00:05:00Z",
                verification_source="source", source_reference="market-result")
            rows = ledger.resolved_predictions()
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["correct"])
            self.assertAlmostEqual(rows[0]["brier"], 0.04)

    def test_duplicate_prediction_and_outcome_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = PredictionLedger(Path(tmp) / "events.jsonl")
            kwargs = dict(prediction_id="p", market_id="m", boundary_utc="t",
                issued_at_utc="t", horizon_minutes=5, model_name="x",
                model_version="1", probability_up=0.6, feature_provenance="h")
            ledger.record_prediction(**kwargs)
            with self.assertRaises(ValueError):
                ledger.record_prediction(**kwargs)
            outcome = dict(prediction_id="p", outcome="UP", verified_at_utc="t2",
                verification_source="source", source_reference="ref")
            ledger.verify_outcome(**outcome)
            with self.assertRaises(ValueError):
                ledger.verify_outcome(**outcome)

    def test_hash_chain_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            ledger = PredictionLedger(path)
            ledger.record_prediction(prediction_id="p", market_id="m",
                boundary_utc="t", issued_at_utc="t", horizon_minutes=5,
                model_name="x", model_version="1", probability_up=0.6,
                feature_provenance="h")
            path.write_text(path.read_text().replace('"probability_up":0.6', '"probability_up":0.7'))
            with self.assertRaises(ValueError):
                ledger.events()

    def test_scoring_reports_accuracy_brier_and_calibration(self):
        rows = [{"label": 1, "predicted_label": 1, "correct": True,
                 "probability_up": 0.8, "brier": 0.04}]
        result = score_predictions(rows)
        self.assertEqual(result["accuracy_pct"], 100)
        self.assertAlmostEqual(result["brier_score"], 0.04)
        self.assertIn("ece_10_bins", result)

    def test_champion_gate_requires_minimum_paired_verified_markets(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = self._ledger(Path(tmp) / "events.jsonl")
            result = compare_champion(ledger.resolved_predictions(),
                incumbent="incumbent", candidate="candidate", min_pairs=20,
                iterations=100)
            self.assertFalse(result["eligible"])
            self.assertEqual(result["paired_rows"], 12)

    def test_champion_gate_promotes_only_clear_paired_improvement(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = self._ledger(Path(tmp) / "events.jsonl")
            result = compare_champion(ledger.resolved_predictions(),
                incumbent="incumbent", candidate="candidate", min_pairs=10,
                iterations=100, block_size=3)
            self.assertTrue(result["eligible"])
            self.assertEqual(result["decision"], "PROMOTE_CANDIDATE")


if __name__ == "__main__":
    unittest.main()
