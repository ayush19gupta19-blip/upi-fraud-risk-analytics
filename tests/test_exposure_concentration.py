import unittest

import load_path  # noqa: F401
import pandas as pd

from src.exposure_concentration import exposure_concentration_report


class ExposureConcentrationTests(unittest.TestCase):
    def test_positive_inr_volume_shares_and_top_parties(self):
        report = exposure_concentration_report(pd.DataFrame({
            "amount": [100, 100, 800, -5, None],
            "sender_id": ["s1", "s1", "s2", "s3", "s2"],
            "receiver_id": ["r1", "r1", "r2", "r1", "r2"],
            "in_review_queue": [0, 1, 1, 0, 0],
        }))
        self.assertEqual(report["positive_count"], 3)
        self.assertEqual(report["positive_volume"], 1000)
        self.assertEqual(report["top_sender_share"], 0.8)
        self.assertEqual(report["top_receiver_share"], 0.8)
        self.assertEqual(report["queue_volume_share"], 0.9)
        self.assertEqual(report["top_senders"].iloc[0]["party"], "s2")
        self.assertTrue(report["amount_is_not_loss"])

    def test_empty_and_nonpositive_amounts_have_no_shares(self):
        empty = exposure_concentration_report(pd.DataFrame())
        self.assertEqual(empty["positive_count"], 0)
        self.assertIsNone(empty["top_sender_share"])
        none = exposure_concentration_report(pd.DataFrame({"amount": [0, -2], "sender_id": ["s", "s"]}))
        self.assertEqual(none["positive_count"], 0)
        self.assertIsNone(none["queue_volume_share"])
