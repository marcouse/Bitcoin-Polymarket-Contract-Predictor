import tempfile, unittest
from pathlib import Path
from v8_casper_archive import append_snapshot, load_archive, to_casper_signals

class CasperExtendedArchiveTests(unittest.TestCase):
    def test_news_and_derivatives_round_trip_with_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"archive.jsonl"
            append_snapshot(p,{"captured_at":2000,"prices":{"coinbase":{"price":100}},
                "funding_rate_bps":2.5,"funding_observed_at":1999,
                "open_interest_change_pct":1.2,"open_interest_usd":1000000,"open_interest_change_window_seconds":600,"open_interest_observed_at":1000,
                "news_sentiment":0.5,"news_items":[{"source":"test","title":"BTC adoption grows",
                "url":"https://example.com/a","published_at":1900}]})
            record=load_archive(p)[0]
            self.assertEqual(len(record["news_items"]),1)
            self.assertEqual(record["funding_rate_bps"],2.5)
            self.assertEqual(record["open_interest_change_pct"],1.2)
            self.assertEqual(record["open_interest_usd"],1000000)
            self.assertEqual(record["open_interest_change_window_seconds"],600)
            signals=to_casper_signals(record)
            self.assertEqual(signals["funding_rate_bps"],2.5)
            self.assertEqual(signals["news_sentiment"],0.5)
            self.assertNotIn("open_interest_change_pct",signals) # older than 15m
    def test_rejects_future_news_timestamp(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"archive.jsonl"
            with self.assertRaises(ValueError):
                append_snapshot(p,{"captured_at":1000,"news_items":[{"title":"x","url":"https://x","published_at":2000}]})
if __name__=="__main__": unittest.main()
