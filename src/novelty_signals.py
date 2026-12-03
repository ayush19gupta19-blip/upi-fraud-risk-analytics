"""Sender novelty signals: first-time beneficiary and device switches.

Aligned with RBI-style monitoring themes (new beneficiaries, device change)
without rewriting the composite rule score. Flags are additive annotations.
"""

from __future__ import annotations

import pandas as pd


def _require(df: pd.DataFrame, cols: set[str]) -> None:
    missing = cols.difference(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")


def annotate_novelty_signals(transactions: pd.DataFrame) -> pd.DataFrame:
    """Flag each row when the receiver or device is new for that sender.

    Chronological per sender:
    - ``new_beneficiary`` = 1 the first time this sender pays this receiver
    - ``device_switch`` = 1 when device_type differs from the sender's previous txn
    """
    _require(transactions, {"sender_id", "receiver_id", "timestamp", "device_type"})
    frame = transactions.copy()
    if not pd.api.types.is_datetime64_any_dtype(frame["timestamp"]):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.sort_values(["sender_id", "timestamp", "transaction_id"] if "transaction_id" in frame.columns else ["sender_id", "timestamp"])
    frame = frame.reset_index(drop=True)

    new_beneficiary = []
    device_switch = []
    seen_receivers: dict[object, set[object]] = {}
    last_device: dict[object, object] = {}

    for row in frame.itertuples(index=False):
        sender = getattr(row, "sender_id")
        receiver = getattr(row, "receiver_id")
        device = getattr(row, "device_type")

        known = seen_receivers.setdefault(sender, set())
        receiver_missing = pd.isna(receiver)
        is_new_recv = not receiver_missing and receiver not in known
        if not receiver_missing:
            known.add(receiver)
        new_beneficiary.append(int(is_new_recv))

        prev = last_device.get(sender)
        if prev is None:
            device_switch.append(0)
        else:
            # Missing devices are not a switch: NaN != NaN is True in Python.
            both_missing = pd.isna(prev) and pd.isna(device)
            same_value = (not pd.isna(prev)) and (not pd.isna(device)) and prev == device
            device_switch.append(0 if both_missing or same_value else 1)
        last_device[sender] = device

    frame["new_beneficiary"] = new_beneficiary
    frame["device_switch"] = device_switch
    return frame


def novelty_summary(annotated: pd.DataFrame) -> dict[str, float]:
    """Aggregate novelty rates for dashboard KPIs."""
    _require(annotated, {"new_beneficiary", "device_switch"})
    n = len(annotated)
    if n == 0:
        return {
            "n_transactions": 0,
            "new_beneficiary_count": 0,
            "device_switch_count": 0,
            "new_beneficiary_rate": 0.0,
            "device_switch_rate": 0.0,
        }
    nb = int(annotated["new_beneficiary"].sum())
    ds = int(annotated["device_switch"].sum())
    return {
        "n_transactions": n,
        "new_beneficiary_count": nb,
        "device_switch_count": ds,
        "new_beneficiary_rate": round(nb / n, 4),
        "device_switch_rate": round(ds / n, 4),
    }
