"""Sweep rule thresholds against labeled synthetic transactions.

Static rules need periodic recalibration. This module grid-searches IQR and
velocity cutoffs and reports precision / recall / F1 versus ``risk_flag``.
"""

from __future__ import annotations

import itertools
from typing import Iterable

import pandas as pd

from src.analyze_data import calculate_metrics, evaluate_rules


def score_at_thresholds(
    transactions: pd.DataFrame,
    *,
    iqr_multiplier: float,
    velocity_threshold: int,
    velocity_window_mins: int = 15,
) -> dict[str, float]:
    """Score one threshold pair and return queue metrics vs risk_flag."""
    if transactions.empty:
        raise ValueError("transactions must not be empty")
    if "risk_flag" not in transactions.columns:
        raise ValueError("transactions require a risk_flag label column")

    scored, _ = evaluate_rules(
        transactions,
        iqr_multiplier=iqr_multiplier,
        velocity_window_mins=velocity_window_mins,
        velocity_threshold=velocity_threshold,
    )
    metrics = calculate_metrics(scored["risk_flag"], scored["in_review_queue"])
    queue_rate = float(scored["in_review_queue"].mean()) if len(scored) else 0.0
    return {
        "iqr_multiplier": float(iqr_multiplier),
        "velocity_threshold": int(velocity_threshold),
        "velocity_window_mins": int(velocity_window_mins),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "tp": float(metrics["tp"]),
        "fp": float(metrics["fp"]),
        "fn": float(metrics["fn"]),
        "queue_rate": queue_rate,
        "n": float(len(scored)),
    }


def backtest_rule_grid(
    transactions: pd.DataFrame,
    *,
    iqr_multipliers: Iterable[float] = (1.0, 1.25, 1.5, 2.0, 2.5),
    velocity_thresholds: Iterable[int] = (2, 3, 4, 5),
    velocity_window_mins: int = 15,
) -> pd.DataFrame:
    """Evaluate every (IQR, velocity) pair and return a ranked metrics table."""
    iqr_multipliers = list(iqr_multipliers)
    velocity_thresholds = list(velocity_thresholds)
    if not iqr_multipliers or not velocity_thresholds:
        raise ValueError("threshold grids must not be empty")
    rows = [
        score_at_thresholds(
            transactions,
            iqr_multiplier=iqr,
            velocity_threshold=vel,
            velocity_window_mins=velocity_window_mins,
        )
        for iqr, vel in itertools.product(list(iqr_multipliers), list(velocity_thresholds))
    ]
    frame = pd.DataFrame(rows)
    return frame.sort_values(["f1", "precision", "recall"], ascending=False).reset_index(drop=True)


def recommend_thresholds(grid: pd.DataFrame) -> dict[str, float]:
    """Pick the row with the highest F1 (ties broken by sort order of the grid)."""
    if grid.empty:
        raise ValueError("grid must not be empty")
    if "f1" not in grid.columns:
        raise ValueError("grid requires an f1 column")
    best = grid.loc[grid["f1"].idxmax()]
    return {
        "iqr_multiplier": float(best["iqr_multiplier"]),
        "velocity_threshold": int(best["velocity_threshold"]),
        "f1": float(best["f1"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "queue_rate": float(best.get("queue_rate", 0.0)),
    }
