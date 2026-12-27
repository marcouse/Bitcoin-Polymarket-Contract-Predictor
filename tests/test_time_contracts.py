import unittest
from datetime import datetime, timezone

import pandas as pd

from time_contracts import parse_epoch_milliseconds, parse_utc_epoch_seconds
from polymarket_forward_backtest import utc_epoch_seconds


class TimestampContractTests(unittest.TestCase):
    def test_explicit_offsets_normalize_to_same_epoch(self):
        self.assertEqual(
            parse_utc_epoch_seconds("2026-04-30T10:25:00-04:00", interval_seconds=300),
            1777559100,
        )
        self.assertEqual(
            parse_utc_epoch_seconds(datetime(2026, 4, 30, 14, 25, tzinfo=timezone.utc), interval_seconds=300),
            1777559100,
        )

    def test_naive_timestamps_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "explicit UTC offset"):
            parse_utc_epoch_seconds("2026-04-30T14:25:00")

    def test_fractional_seconds_are_rejected_not_truncated(self):
        with self.assertRaisesRegex(ValueError, "whole-second precision"):
            parse_utc_epoch_seconds("2026-04-30T14:25:00.000001Z")

    def test_sub_microsecond_fraction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "whole-second precision"):
            parse_utc_epoch_seconds("2026-04-30T14:25:00.000000001Z")

    def test_non_five_minute_boundary_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not aligned"):
            parse_utc_epoch_seconds("2026-04-30T14:26:00Z", interval_seconds=300)

    def test_epoch_milliseconds_require_correct_scale_and_minute_alignment(self):
        self.assertEqual(parse_epoch_milliseconds(1777559100000), 1777559100000)
        for invalid in (1777559100, 1777559100000000, 1777559100123, float("nan")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    parse_epoch_milliseconds(invalid)

    def test_pandas_microsecond_resolution_keeps_exact_epoch_seconds(self):
        values = pd.Series(pd.to_datetime([
            "2026-04-30T14:25:00.000000Z",
            "2026-04-30T14:30:00.000000Z",
        ]).as_unit("us"))
        self.assertEqual(utc_epoch_seconds(values).tolist(), [1777559100, 1777559400])

    def test_pandas_microsecond_fraction_is_not_silently_truncated(self):
        values = pd.Series(["2026-04-30T14:25:00.000001Z"])
        with self.assertRaisesRegex(ValueError, "whole-second precision"):
            utc_epoch_seconds(values)


if __name__ == "__main__":
    unittest.main()
