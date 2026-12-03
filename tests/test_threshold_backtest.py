"""Tests for rule-threshold backtesting against synthetic ground truth."""

import unittest

import load_path  # noqa: F401

import pandas as pd

from src.threshold_backtest import (
    backtest_rule_grid,
    recommend_thresholds,
    score_at_thresholds,
)


def _labeled_frame() -> pd.DataFrame:
    """Five rows with a known risk_flag column for precision/recall checks."""
    return pd.DataFrame(
        {
            "transaction_id": [f"T{i}" for i in range(5)],
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01 10:00",
                    "2026-01-01 10:02",
                    "2026-01-01 10:04",
                    "2026-01-02 03:00",
                    "2026-01-02 14:00",
                ]
            ),
            "sender_id": ["A", "A", "A", "B", "C"],
            "receiver_id": ["R1", "R2", "R3", "R4", "R5"],
            "amount": [500.0, 600.0, 700.0, 8000.0, 200.0],
            "upi_channel": ["App", "App", "App", "Collect Request", "QR"],
            "risk_flag": [0, 0, 1, 1, 0],
        }
    )


class ThresholdBacktestTests(unittest.TestCase):
    def test_score_at_thresholds_returns_metrics_dict(self):
        metrics = score_at_thresholds(
            _labeled_frame(),
            iqr_multiplier=1.5,
            velocity_threshold=3,
            velocity_window_mins=15,
        )
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1", metrics)
        self.assertIn("queue_rate", metrics)
        self.assertGreaterEqual(metrics["f1"], 0.0)
        self.assertLessEqual(metrics["f1"], 1.0)

    def test_backtest_rule_grid_covers_all_pairs(self):
        grid = backtest_rule_grid(
            _labeled_frame(),
            iqr_multipliers=(1.0, 1.5),
            velocity_thresholds=(2, 3),
        )
        self.assertEqual(len(grid), 4)
        self.assertTrue({"iqr_multiplier", "velocity_threshold", "f1"}.issubset(grid.columns))

    def test_recommend_thresholds_picks_best_f1(self):
        grid = backtest_rule_grid(
            _labeled_frame(),
            iqr_multipliers=(1.0, 2.5),
            velocity_thresholds=(3,),
        )
        best = recommend_thresholds(grid)
        self.assertEqual(best["iqr_multiplier"], float(grid.loc[grid["f1"].idxmax(), "iqr_multiplier"]))
        self.assertIn("f1", best)

    def test_rejects_empty_and_missing_label(self):
        empty = _labeled_frame().iloc[0:0]
        with self.assertRaises(ValueError):
            score_at_thresholds(empty, iqr_multiplier=1.5, velocity_threshold=3)
        bare = _labeled_frame().drop(columns=["risk_flag"])
        with self.assertRaises(ValueError):
            score_at_thresholds(bare, iqr_multiplier=1.5, velocity_threshold=3)


    def test_rejects_empty_threshold_grids(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            backtest_rule_grid(_labeled_frame(), iqr_multipliers=())
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            backtest_rule_grid(_labeled_frame(), velocity_thresholds=())


if __name__ == "__main__":
    unittest.main()
