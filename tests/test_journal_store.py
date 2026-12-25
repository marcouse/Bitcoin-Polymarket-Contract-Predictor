import os
import tempfile
import unittest

from journal_store import JournalStore, closing_window_stats


class JournalStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = JournalStore(sqlite_path=os.path.join(self.tmp.name, "journal.sqlite"))

    def tearDown(self):
        self.tmp.cleanup()

    def sample_record(self):
        return {
            "created_utc": "2026-12-25T14:09:00+00:00",
            "market": "BTC Up or Down 5m",
            "slug": "btc-updown-5m-test",
            "horizon": "5m",
            "window_start": "2026-12-25T14:05:00Z",
            "window_end": "2026-12-25T14:10:00Z",
            "price_to_beat": 49709.18,
            "reference_latest": 49796.24,
            "closing_average": 49790.0,
            "reference_side": "UP",
            "reference_status": "provisional_proxy_average",
            "technical_score": 7.2,
            "technical_side": "NO TRADE",
            "seconds_left": 8.0,
            "engine_scores": '{"1m": {}, "5m": {}}',
            "notes": "Proxy observations only.",
        }

    def test_auto_logging_creates_one_contract_row(self):
        record = self.sample_record()
        self.assertEqual(self.store.save_automatic(record), "created")
        record["reference_latest"] = 49801.0
        record["closing_average"] = 49795.0
        self.assertEqual(self.store.save_automatic(record), "updated")
        rows = self.store.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0]["reference_latest"], 49801.0)

    def test_auto_refresh_does_not_overwrite_verified_outcome(self):
        record = self.sample_record()
        self.store.save_automatic(record)
        row_id = int(self.store.rows().iloc[0]["id"])
        self.store.save_official_outcome(row_id, "UP")
        record["reference_latest"] = 49801.0
        self.store.save_automatic(record)
        rows = self.store.rows()
        self.assertEqual(rows.iloc[0]["official_outcome"], "UP")

    def test_manual_records_remain_supported(self):
        self.store.save(self.sample_record())
        self.assertEqual(len(self.store.rows()), 1)

    def test_closing_window_counts_unique_seconds_and_exposes_gaps(self):
        rows = [
            {"timestamp": 100, "close": 10.0},
            {"timestamp": 100, "close": 11.0},  # duplicate second
            {"timestamp": 101, "close": 12.0},
            {"timestamp": 103, "close": 13.0},
        ]
        stats = closing_window_stats(rows, 100, 104)
        self.assertEqual(stats["received"], 3)
        self.assertEqual(stats["expected"], 4)
        self.assertEqual(stats["missing_seconds"], [102])
        self.assertEqual(stats["rows"][0]["close"], 11.0)


if __name__ == "__main__":
    unittest.main()
