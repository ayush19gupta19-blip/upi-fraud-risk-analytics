"""Analyst decision mix against the current transaction table."""

import pandas as pd


def _canonical_status(value) -> str | None:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered.startswith("approved"):
        return "Approved"
    if lowered.startswith("blocked"):
        return "Blocked"
    if "kyc" in lowered:
        return "KYC Triggered"
    return None


def analyst_outcome_report(transactions: pd.DataFrame, actions: pd.DataFrame) -> dict:
    """Summarize persisted analyst actions. Does not change risk scores."""
    tx = transactions.copy() if transactions is not None else pd.DataFrame()
    act = actions.copy() if actions is not None and len(actions) else pd.DataFrame(
        columns=["transaction_id", "status", "updated_at"]
    )
    if "transaction_id" not in tx:
        tx["transaction_id"] = pd.Series(dtype="string")
    if "in_review_queue" not in tx:
        tx["in_review_queue"] = 0
    ids = set(tx["transaction_id"].astype("string"))
    act["transaction_id"] = act.get("transaction_id", pd.Series(dtype="string")).astype("string")
    act["canonical_status"] = act["status"].map(_canonical_status) if "status" in act else None
    unmatched = int((~act["transaction_id"].isin(ids)).sum()) if len(act) else 0
    matched = act[act["transaction_id"].isin(ids)].copy() if len(act) else act
    unknown = int(matched["canonical_status"].isna().sum()) if len(matched) else 0
    decided_rows = matched[matched["canonical_status"].notna()] if len(matched) else matched
    by_status = decided_rows["canonical_status"].value_counts().to_dict() if len(decided_rows) else {}
    queue = tx[pd.to_numeric(tx["in_review_queue"], errors="coerce").eq(1)]
    queue_ids = set(queue["transaction_id"].astype("string"))
    decided_queue = int(decided_rows["transaction_id"].astype("string").isin(queue_ids).sum()) if len(decided_rows) else 0
    pending_queue = int(len(queue) - decided_queue)
    joined = tx.merge(decided_rows, on="transaction_id", how="inner") if len(decided_rows) else pd.DataFrame()
    if len(joined) and "risk_flag" in joined:
        flag = pd.to_numeric(joined["risk_flag"], errors="coerce")
        blocked_flag = int(((joined["canonical_status"] == "Blocked") & flag.eq(1)).sum())
        approved_flag = int(((joined["canonical_status"] == "Approved") & flag.eq(1)).sum())
    else:
        blocked_flag = approved_flag = None
    hours = None
    if len(joined) and "timestamp" in joined and "updated_at" in joined:
        start = pd.to_datetime(joined["timestamp"], errors="coerce", utc=True)
        end = pd.to_datetime(joined["updated_at"], errors="coerce", utc=True)
        delta = (end - start).dt.total_seconds() / 3600.0
        valid = delta.dropna()
        hours = float(valid.median()) if not valid.empty else None
    queue_n = int(len(queue))
    return {
        "decided": int(len(decided_rows)),
        "pending_queue": pending_queue,
        "unmatched_actions": unmatched,
        "unknown_status": unknown,
        "by_status": {str(k): int(v) for k, v in by_status.items()},
        "queue_decision_rate": (decided_queue / queue_n) if queue_n else None,
        "blocked_with_injected_flag": blocked_flag,
        "approved_with_injected_flag": approved_flag,
        "median_hours_to_decision": hours,
    }
