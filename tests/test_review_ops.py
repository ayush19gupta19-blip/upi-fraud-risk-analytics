"""Tests for review-queue operations metrics (aging buckets, SLA)."""

import unittest

from datetime import datetime, timezone

import load_path  # noqa: F401

import pandas as pd

from src.review_ops import age_buckets, queue_sla_report


class ReviewOpsTests(unittest.TestCase):
    def test_age_buckets_assign_labels(self):
        now = pd.Timestamp("2026-01-10 12:00:00")
        frame = pd.DataFrame(
            {
                "transaction_id": ["A", "B", "C", "D"],
                "timestamp": pd.to_datetime(
                    [
                        "2026-01-10 11:30:00",  # 0.5h
                        "2026-01-10 08:00:00",  # 4h
                        "2026-01-09 12:00:00",  # 24h
                        "2026-01-07 12:00:00",  # 72h
                    ]
                ),
                "in_review_queue": [1, 1, 1, 0],
                "risk_level": ["High", "Medium", "High", "Low"],
            }
        )
        aged = age_buckets(frame, as_of=now)
        self.assertEqual(aged.loc[aged["transaction_id"] == "A", "age_bucket"].iloc[0], "0-1h")
        self.assertEqual(aged.loc[aged["transaction_id"] == "B", "age_bucket"].iloc[0], "1-8h")
        self.assertEqual(aged.loc[aged["transaction_id"] == "C", "age_bucket"].iloc[0], "8-48h")
        # non-queue rows get age_hours but bucket still computed
        self.assertIn("age_hours", aged.columns)

    def test_queue_sla_report_focuses_on_queue(self):
        now = pd.Timestamp("2026-01-10 12:00:00")
        frame = pd.DataFrame(
            {
                "transaction_id": ["A", "B", "C"],
                "timestamp": pd.to_datetime(
                    ["2026-01-10 11:00", "2026-01-09 10:00", "2026-01-08 12:00"]
                ),
                "in_review_queue": [1, 1, 0],
                "risk_level": ["High", "Medium", "Low"],
                "risk_score": [70, 40, 0],
            }
        )
        report = queue_sla_report(frame, as_of=now, sla_hours=24.0)
        self.assertEqual(report["queue_size"], 2)
        # B is 26h old -> breached under a 24h SLA
        self.assertEqual(report["breached_sla"], 1)
        self.assertIn("breach_rate", report)
        self.assertIn("by_bucket", report)
        self.assertIn("by_risk_level", report)

    def test_empty_queue_safe(self):
        frame = pd.DataFrame(
            {
                "transaction_id": ["A"],
                "timestamp": [pd.Timestamp("2026-01-01")],
                "in_review_queue": [0],
                "risk_level": ["Low"],
                "risk_score": [0],
            }
        )
        report = queue_sla_report(frame, as_of=pd.Timestamp("2026-01-02"), sla_hours=24)
        self.assertEqual(report["queue_size"], 0)
        self.assertEqual(report["breached_sla"], 0)

    def test_missing_timestamps_excluded_from_sla(self):
        now = pd.Timestamp("2026-01-10 12:00:00")
        frame = pd.DataFrame(
            {
                "transaction_id": ["ok", "bad"],
                "timestamp": [pd.Timestamp("2026-01-09 10:00:00"), pd.NaT],
                "in_review_queue": [1, 1],
                "risk_level": ["High", "High"],
            }
        )
        aged = age_buckets(frame, as_of=now)
        self.assertEqual(aged.loc[aged["transaction_id"] == "bad", "age_bucket"].iloc[0], "unknown")
        report = queue_sla_report(frame, as_of=now, sla_hours=24.0)
        self.assertEqual(report["queue_size"], 1)
        self.assertEqual(report["skipped_bad_timestamps"], 1)
        self.assertEqual(report["breached_sla"], 1)
        self.assertFalse(pd.isna(report["mean_age_hours"]))


if __name__ == "__main__":
    unittest.main()
