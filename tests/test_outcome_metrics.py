import unittest

import load_path  # noqa: F401
import pandas as pd

from src.outcome_metrics import analyst_outcome_report


class AnalystOutcomeReportTests(unittest.TestCase):
    def test_counts_decisions_and_queue_resolution_without_changing_risk(self):
        transactions = pd.DataFrame({
            "transaction_id": ["t1", "t2", "t3", "t4"],
            "in_review_queue": [1, 1, 1, 0],
            "risk_flag": [1, 0, 1, 0],
            "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z", "2024-01-01T02:00:00Z", "2024-01-01T03:00:00Z"],
        })
        actions = pd.DataFrame({
            "transaction_id": ["t1", "t2", "missing"],
            "status": ["Approved ✅", "Blocked 🚫", "KYC Triggered ⚠️"],
            "updated_at": ["2024-01-01T02:00:00+00:00", "2024-01-01T04:00:00+00:00", "2024-01-01T05:00:00+00:00"],
        })

        report = analyst_outcome_report(transactions, actions)

        self.assertEqual(report["decided"], 2)
        self.assertEqual(report["pending_queue"], 1)
        self.assertEqual(report["unmatched_actions"], 1)
        self.assertEqual(report["by_status"]["Approved"], 1)
        self.assertEqual(report["by_status"]["Blocked"], 1)
        self.assertEqual(report["queue_decision_rate"], 2 / 3)
        self.assertEqual(report["blocked_with_injected_flag"], 0)
        self.assertEqual(report["approved_with_injected_flag"], 1)
        self.assertEqual(report["median_hours_to_decision"], 2.5)
        self.assertEqual(list(transactions["in_review_queue"]), [1, 1, 1, 0])

    def test_empty_actions_and_unknown_status_are_reported(self):
        transactions = pd.DataFrame({
            "transaction_id": ["t1"], "in_review_queue": [1], "risk_flag": [0],
        })
        empty = analyst_outcome_report(transactions, pd.DataFrame())
        self.assertEqual(empty["decided"], 0)
        self.assertEqual(empty["pending_queue"], 1)
        self.assertIsNone(empty["median_hours_to_decision"])

        unknown = analyst_outcome_report(
            transactions,
            pd.DataFrame({"transaction_id": ["t1"], "status": ["  "], "updated_at": [None]}),
        )
        self.assertEqual(unknown["unknown_status"], 1)
        self.assertEqual(unknown["decided"], 0)
