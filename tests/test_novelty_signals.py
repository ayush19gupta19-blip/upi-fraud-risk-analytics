"""Tests for sender novelty signals (new device, first-time beneficiary)."""

import unittest

import load_path  # noqa: F401

import pandas as pd

from src.novelty_signals import annotate_novelty_signals, novelty_summary


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["T1", "T2", "T3", "T4", "T5"],
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01 10:00",
                    "2026-01-01 11:00",
                    "2026-01-01 12:00",
                    "2026-01-02 09:00",
                    "2026-01-02 10:00",
                ]
            ),
            "sender_id": ["S1", "S1", "S1", "S2", "S1"],
            "receiver_id": ["R1", "R1", "R2", "R9", "R3"],
            "device_type": ["Android", "Android", "iOS", "Android", "iOS"],
            "amount": [100.0, 120.0, 130.0, 200.0, 140.0],
            "upi_channel": ["App"] * 5,
        }
    )


class NoveltySignalTests(unittest.TestCase):
    def test_first_seen_receiver_and_device_switch_flags(self):
        out = annotate_novelty_signals(_frame())
        # T1: first ever for S1 -> new receiver, new device baseline (not a switch)
        t1 = out.loc[out["transaction_id"] == "T1"].iloc[0]
        self.assertEqual(int(t1["new_beneficiary"]), 1)
        self.assertEqual(int(t1["device_switch"]), 0)

        # T2: same receiver + same device
        t2 = out.loc[out["transaction_id"] == "T2"].iloc[0]
        self.assertEqual(int(t2["new_beneficiary"]), 0)
        self.assertEqual(int(t2["device_switch"]), 0)

        # T3: new receiver R2 + device Android->iOS
        t3 = out.loc[out["transaction_id"] == "T3"].iloc[0]
        self.assertEqual(int(t3["new_beneficiary"]), 1)
        self.assertEqual(int(t3["device_switch"]), 1)

        # T5: new receiver R3, device still iOS from prior S1 txn
        t5 = out.loc[out["transaction_id"] == "T5"].iloc[0]
        self.assertEqual(int(t5["new_beneficiary"]), 1)
        self.assertEqual(int(t5["device_switch"]), 0)

    def test_novelty_summary_counts(self):
        out = annotate_novelty_signals(_frame())
        summary = novelty_summary(out)
        self.assertEqual(summary["n_transactions"], 5)
        self.assertEqual(summary["new_beneficiary_count"], 4)  # T1,T3,T4,T5
        self.assertEqual(summary["device_switch_count"], 1)
        self.assertIn("new_beneficiary_rate", summary)

    def test_requires_columns(self):
        with self.assertRaises(ValueError):
            annotate_novelty_signals(pd.DataFrame({"sender_id": ["A"]}))

    def test_missing_device_values_do_not_false_switch(self):
        frame = pd.DataFrame(
            {
                "transaction_id": ["T1", "T2", "T3"],
                "timestamp": pd.to_datetime(
                    ["2026-01-01 10:00", "2026-01-01 11:00", "2026-01-01 12:00"]
                ),
                "sender_id": ["S1", "S1", "S1"],
                "receiver_id": ["R1", "R2", "R3"],
                "device_type": [pd.NA, pd.NA, pd.NA],
                "amount": [1.0, 1.0, 1.0],
                "upi_channel": ["App", "App", "App"],
            }
        )
        out = annotate_novelty_signals(frame)
        self.assertEqual(out["device_switch"].tolist(), [0, 0, 0])


    def test_missing_receivers_are_not_new_beneficiaries(self):
        frame = _frame().iloc[:4].copy()
        frame["receiver_id"] = pd.Series(
            [pd.NA, float("nan"), "R1", pd.NA], dtype="object"
        )
        out = annotate_novelty_signals(frame)
        self.assertEqual(out["new_beneficiary"].tolist(), [0, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
