"""Review-queue aging and simple SLA reporting for analyst ops."""

from __future__ import annotations

import pandas as pd

def _age_hours(timestamps: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    ts = timestamps if pd.api.types.is_datetime64_any_dtype(timestamps) else pd.to_datetime(timestamps, errors="coerce")
    delta = (pd.Timestamp(as_of) - ts).dt.total_seconds() / 3600.0
    return delta.clip(lower=0.0)


def _bucket_label(hours: float) -> str:
    if hours < 1.0:
        return "0-1h"
    if hours < 8.0:
        return "1-8h"
    if hours < 48.0:
        return "8-48h"
    return "48h+"


def age_buckets(transactions: pd.DataFrame, *, as_of: pd.Timestamp) -> pd.DataFrame:
    """Attach age_hours and age_bucket from each row's timestamp to as_of."""
    if "timestamp" not in transactions.columns:
        raise ValueError("transactions require a timestamp column")
    frame = transactions.copy()
    frame["age_hours"] = _age_hours(frame["timestamp"], as_of).round(2)
    frame["age_bucket"] = frame["age_hours"].map(_bucket_label)
    return frame


def queue_sla_report(
    transactions: pd.DataFrame,
    *,
    as_of: pd.Timestamp,
    sla_hours: float = 24.0,
) -> dict:
    """Summarize open review-queue items by age bucket and risk level."""
    if sla_hours < 0:
        raise ValueError("sla_hours must be non-negative")
    aged = age_buckets(transactions, as_of=as_of)
    if "in_review_queue" not in aged.columns:
        raise ValueError("transactions require in_review_queue")

    queue = aged[aged["in_review_queue"] == 1].copy()
    if queue.empty:
        return {
            "queue_size": 0,
            "breached_sla": 0,
            "breach_rate": 0.0,
            "mean_age_hours": 0.0,
            "sla_hours": float(sla_hours),
            "by_bucket": {},
            "by_risk_level": {},
        }

    breached = int((queue["age_hours"] > sla_hours).sum())
    by_bucket = queue["age_bucket"].value_counts().to_dict()
    if "risk_level" in queue.columns:
        by_risk = queue["risk_level"].value_counts().to_dict()
    else:
        by_risk = {}

    return {
        "queue_size": int(len(queue)),
        "breached_sla": breached,
        "breach_rate": round(breached / len(queue), 4),
        "mean_age_hours": round(float(queue["age_hours"].mean()), 2),
        "sla_hours": float(sla_hours),
        "by_bucket": {str(k): int(v) for k, v in by_bucket.items()},
        "by_risk_level": {str(k): int(v) for k, v in by_risk.items()},
    }
