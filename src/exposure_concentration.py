"""Positive INR volume concentration. Amount is not realized loss."""

import pandas as pd


def exposure_concentration_report(df: pd.DataFrame) -> dict:
    """Share of positive transaction amount by sender, receiver, and review queue."""
    empty_parties = pd.DataFrame(columns=["party", "volume", "share"])
    frame = df.copy() if df is not None else pd.DataFrame()
    amounts = pd.to_numeric(frame["amount"], errors="coerce") if "amount" in frame else pd.Series(dtype=float)
    positive = frame.loc[amounts > 0].copy() if len(frame) else frame
    if len(positive):
        positive["amount"] = pd.to_numeric(positive["amount"], errors="coerce")
    volume = float(positive["amount"].sum()) if len(positive) else 0.0

    def party_table(column: str) -> pd.DataFrame:
        if column not in positive or not volume:
            return empty_parties.copy()
        grouped = (
            positive.groupby(positive[column].astype("string"), dropna=False)["amount"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        grouped.columns = ["party", "volume"]
        grouped["share"] = grouped["volume"] / volume
        return grouped

    senders = party_table("sender_id")
    receivers = party_table("receiver_id")
    queue_share = None
    if volume and "in_review_queue" in positive:
        queue = pd.to_numeric(positive["in_review_queue"], errors="coerce").eq(1)
        queue_share = float(positive.loc[queue, "amount"].sum() / volume)
    return {
        "positive_count": int(len(positive)),
        "positive_volume": volume if volume else 0,
        "top_sender_share": float(senders.iloc[0]["share"]) if len(senders) else None,
        "top_receiver_share": float(receivers.iloc[0]["share"]) if len(receivers) else None,
        "queue_volume_share": queue_share,
        "top_senders": senders,
        "top_receivers": receivers,
        "amount_is_not_loss": True,
    }
