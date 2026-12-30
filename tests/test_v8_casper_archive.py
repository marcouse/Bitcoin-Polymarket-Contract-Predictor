import tempfile
import unittest
from pathlib import Path

from v8_casper_archive import append_snapshot, load_archive, to_casper_signals


class CasperArchiveTests(unittest.TestCase):
    def test_append_and_load_preserves_missing_as_null(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"casper.jsonl"
            append_snapshot(path, {
                "captured_at": 1000,
                "prices": {"coinbase": {"price": 90000}, "kraken": {"price": 90010}},
            })
            records = load_archive(path)
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0]["funding_rate_bps"])
        self.assertIsNone(records[0]["news_sentiment"])

    def test_rejects_non_monotonic_archive_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"casper.jsonl"
            append_snapshot(path, {"captured_at": 1000, "prices": {}})
            with self.assertRaises(ValueError):
                append_snapshot(path, {"captured_at": 1000, "prices": {}})
            # A valid append can be made, but a deliberately out-of-order archive is rejected.
            path.write_text(path.read_text() + '{"schema_version":1,"captured_at":999,"prices":{}}\n')
            with self.assertRaises(ValueError):
                load_archive(path)

    def test_derive_cross_exchange_returns_without_fabricating_fields(self):
        previous = {
            "captured_at": 1000,
            "prices": {
                "coinbase": {"price": 100.0, "observed_at": 1000},
                "kraken": {"price": 101.0, "observed_at": 1000},
            },
        }
        current = {
            "captured_at": 1060,
            "prices": {
                "coinbase": {"price": 100.1, "observed_at": 1060},
                "kraken": {"price": 101.1, "observed_at": 1060},
            },
            "funding_rate_bps": None,
        }
        signals = to_casper_signals(current, previous)
        self.assertIn("cross_exchange_returns_bps", signals)
        self.assertNotIn("funding_rate_bps", signals)
        self.assertIn("news_sentiment", signals["data_quality"]["missing_families"])

    def test_stale_price_data_is_not_used(self):
        current = {
            "captured_at": 2000,
            "prices": {"coinbase": {"price": 100, "observed_at": 1000}},
        }
        signals = to_casper_signals(current, None, max_age_seconds=120)
        self.assertEqual(signals["data_quality"]["fresh_price_venues"], [])
        self.assertNotIn("cross_exchange_returns_bps", signals)


if __name__ == "__main__":
    unittest.main()
