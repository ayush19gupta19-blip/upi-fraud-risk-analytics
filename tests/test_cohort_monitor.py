import unittest

import load_path  # noqa: F401
import pandas as pd

from src.cohort_monitor import weekly_cohort_report


class WeeklyCohortReportTests(unittest.TestCase):
    def test_compares_latest_two_weeks_and_reports_quality_and_channel_delta(self):
        df = pd.DataFrame({
            "timestamp": ["2024-01-01T00:00:00+05:30", "2024-01-02T00:00:00+05:30", "2024-01-08T00:00:00+05:30", None],
            "amount": [10, -2, 30, "bad"],
            "sender_id": ["s1", None, "s2", "s3"],
            "receiver_id": ["r1", "r2", "r3", None],
            "upi_channel": ["App", "QR", "QR", "Other"],
            "in_review_queue": [0, 1, 1, 0],
        })
        report = weekly_cohort_report(df)
        self.assertEqual(report["current"]["count"], 2)
        self.assertEqual(report["previous"]["count"], 1)
        self.assertEqual(report["current"]["median_amount"], 30)
        self.assertEqual(report["current"]["review_queue_rate"], 1)
        self.assertEqual(report["current"]["quality"]["amount_invalid_rate"], 0.5)
        self.assertEqual(report["undated"], {"count": 1, "missing": 1, "invalid": 0})
        self.assertEqual(report["channels"].loc[report["channels"]["channel"] == "QR", "share_delta"].iloc[0], 1.0)

    def test_empty_single_period_and_missing_optional_fields(self):
        empty = weekly_cohort_report(pd.DataFrame())
        self.assertEqual(empty["current"]["count"], 0)
        one = weekly_cohort_report(pd.DataFrame({"timestamp": ["2024-01-01"], "amount": [5]}))
        self.assertEqual(one["current"]["count"], 1)
        self.assertEqual(one["previous"]["count"], 0)
        self.assertIsNone(one["current"]["quality"]["sender_missing_rate"])
        self.assertTrue(one["channels"].empty)

    def test_invalid_and_missing_timestamps_are_counted_outside_date_cohorts(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-01", None, "not-a-date"], "amount": [1, 2, 3]
        }))

        self.assertEqual(report["current"]["count"], 1)
        self.assertEqual(report["undated"], {"count": 2, "missing": 1, "invalid": 1})

    def test_mixed_timezone_offsets_are_grouped_consistently(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-01T00:00:00+00:00", "2024-01-01T03:00:00+03:00"],
            "amount": [10, 20],
        }))

        self.assertEqual(report["current"]["count"], 2)

    def test_queue_rate_is_none_when_values_are_all_missing(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-01"], "amount": [5], "in_review_queue": [None]
        }))

        self.assertIsNone(report["current"]["review_queue_rate"])

    def test_queue_rate_uses_only_binary_values_and_reports_quality(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "amount": [1, 2, 3, 4], "in_review_queue": [0, 1, 2, None],
        }))

        self.assertEqual(report["current"]["review_queue_rate"], 0.5)
        self.assertEqual(report["current"]["quality"]["review_queue_missing_rate"], 0.25)
        self.assertEqual(report["current"]["quality"]["review_queue_invalid_rate"], 0.25)

    def test_channel_shares_ignore_blank_values_and_normalize_valid_channels(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "amount": [1, 2, 3], "upi_channel": ["App", "  ", None],
        }))

        self.assertEqual(report["channels"]["channel"].tolist(), ["App"])
        self.assertEqual(report["channels"]["current_share"].tolist(), [1.0])
        self.assertEqual(report["current"]["quality"]["channel_missing_rate"], 1 / 3)
        self.assertEqual(report["current"]["quality"]["channel_invalid_rate"], 1 / 3)

    def test_missing_previous_week_has_no_comparable_quality_or_channel_delta(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-08"], "amount": [10], "upi_channel": ["QR"]
        }))

        self.assertIsNone(report["previous"]["quality"]["amount_missing_rate"])
        self.assertIsNone(report["channels"].iloc[0]["previous_share"])
        self.assertIsNone(report["channels"].iloc[0]["share_delta"])

    def test_invalid_present_identifiers_and_missing_channel_are_distinct(self):
        report = weekly_cohort_report(pd.DataFrame({
            "timestamp": ["2024-01-01", "2024-01-02"], "amount": [1, 2],
            "sender_id": ["", "s"], "receiver_id": ["r", "r"], "upi_channel": [None, "App"],
        }))
        self.assertEqual(report["current"]["quality"]["sender_invalid_rate"], 0.5)
        self.assertEqual(report["current"]["quality"]["channel_missing_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
