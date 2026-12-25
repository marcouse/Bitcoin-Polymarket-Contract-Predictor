import json
import os
import tempfile
import unittest
from pathlib import Path

from journal_store import JournalStore
from ingest_proxy_archive import ingest_snapshot_file


class ProxyArchiveIngestionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = JournalStore(sqlite_path=str(root / "journal.sqlite"))
        self.path = root / "observations.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def snapshot(self, **overrides):
        item = {
            "observed_utc": "2026-12-25T10:06:00+00:00",
            "slug": "btc-updown-5m-example",
            "market": "BTC Up or Down 5m",
            "horizon": "5m",
            "window_start": "2026-12-25T10:00:00Z",
            "window_end": "2026-12-25T10:05:00Z",
            "price_to_beat": 50000.0,
            "latest_reference": 50010.0,
            "closing_observation_count": 58,
            "closing_proxy_average": 50008.0,
            "proxy_side": "UP",
            "source": "Polymarket US public 1s history proxy; not verified official 60 BRTI observations",
        }
        item.update(overrides)
        return item

    def write(self, items):
        self.path.write_text("\\n".join(json.dumps(x) for x in items) + "\\n", encoding="utf-8")

    def test_imports_one_eligible_contract_and_is_idempotent(self):
        self.write([self.snapshot(), self.snapshot(observed_utc="2026-12-25T10:06:05+00:00")])
        first = ingest_snapshot_file(self.path, self.store)
        second = ingest_snapshot_file(self.path, self.store)
        self.assertEqual(first["created"], 1)
        self.assertEqual(second["updated"], 1)
        rows = self.store.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.iloc[0]["reference_status"], "provisional_proxy_average")
        self.assertIsNone(rows.iloc[0]["official_outcome"])
        self.assertIn("NOT the official", rows.iloc[0]["notes"])

    def test_rejects_insufficient_or_non_proxy_records(self):
        self.write([
            self.snapshot(closing_observation_count=54),
            self.snapshot(slug="other", source="official BRTI ticks"),
        ])
        result = ingest_snapshot_file(self.path, self.store)
        self.assertEqual(result["eligible"], 0)
        self.assertEqual(len(self.store.rows()), 0)


if __name__ == "__main__":
    unittest.main()
