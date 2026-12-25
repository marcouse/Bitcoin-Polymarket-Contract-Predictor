import unittest

import pandas as pd

from polymarket_forward_backtest import utc_epoch_seconds


class PolymarketTimestampTests(unittest.TestCase):
    def test_five_minute_boundaries_remain_distinct_unix_seconds(self):
        boundaries = pd.Series([
            "2026-04-30T14:25:00+00:00",
            "2026-04-30T14:30:00+00:00",
            "2026-04-30T14:35:00+00:00",
        ])
        epochs = utc_epoch_seconds(boundaries)

        self.assertEqual(epochs.tolist(), [
            1777559100,
            1777559400,
            1777559700,
        ])
        self.assertEqual(epochs.diff().dropna().tolist(), [300, 300])
        self.assertEqual(epochs.nunique(), 3)

    def test_non_utc_offsets_normalize_to_same_epoch(self):
        boundaries = pd.Series([
            "2026-04-30T14:25:00+00:00",
            "2026-04-30T10:25:00-04:00",
        ])
        epochs = utc_epoch_seconds(boundaries)
        self.assertEqual(epochs.nunique(), 1)
        self.assertEqual(int(epochs.iloc[0]), 1777559100)


if __name__ == "__main__":
    unittest.main()
