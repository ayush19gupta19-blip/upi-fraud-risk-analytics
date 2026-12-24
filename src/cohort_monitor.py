"""Deterministic weekly cohort and input-quality monitoring."""

import pandas as pd


def weekly_cohort_report(df: pd.DataFrame) -> dict:
    """Compare the latest observed week with the preceding calendar week."""
    frame = df.copy()
    timestamp_values = frame["timestamp"] if "timestamp" in frame else pd.Series(pd.NA, index=frame.index)
    timestamps = pd.to_datetime(timestamp_values, errors="coerce", utc=True)
    timestamps = pd.Series(timestamps.array.tz_convert(None), index=frame.index)
    timestamp_missing = timestamp_values.isna() | timestamp_values.astype("string").str.strip().eq("").fillna(False)
    undated = {
        "count": int(timestamps.isna().sum()),
        "missing": int(timestamp_missing.sum()),
        "invalid": int((timestamps.isna() & ~timestamp_missing).sum()),
    }
    frame["_week"] = timestamps.dt.to_period("W-SUN").dt.start_time
    weeks = sorted(frame["_week"].dropna().unique())
    current_week = weeks[-1] if weeks else None
    previous_week = current_week - pd.Timedelta(days=7) if current_week is not None else None

    def cohort(week):
        rows = frame[frame["_week"] == week] if week is not None else frame.iloc[0:0]
        n = len(rows)
        quality = {}
        fields = (
            ("amount", "amount"), ("sender", "sender_id"),
            ("receiver", "receiver_id"), ("channel", "upi_channel"),
            ("review_queue", "in_review_queue"),
        )
        for name, column in fields:
            if column not in frame:
                quality[f"{name}_missing_rate"] = None
                quality[f"{name}_invalid_rate"] = None
                continue
            values = rows[column]
            missing = values.isna()
            if name == "amount":
                parsed = pd.to_numeric(values, errors="coerce")
                invalid = (parsed.isna() | (parsed <= 0)) & ~missing
            elif name == "review_queue":
                parsed = pd.to_numeric(values, errors="coerce")
                invalid = ~parsed.isin([0, 1]) & ~missing
            else:
                invalid = values.astype("string").str.strip().eq("").fillna(False)
            quality[f"{name}_missing_rate"] = float(missing.mean()) if n else None
            quality[f"{name}_invalid_rate"] = float(invalid.mean()) if n else None
        amounts = pd.to_numeric(rows["amount"], errors="coerce") if "amount" in rows else pd.Series(dtype=float)
        amounts = amounts[amounts > 0]
        queue_values = (
            pd.to_numeric(rows["in_review_queue"], errors="coerce")
            if n and "in_review_queue" in rows else pd.Series(dtype=float)
        )
        valid_queue_values = queue_values[queue_values.isin([0, 1])]
        queue_rate = float(valid_queue_values.mean()) if not valid_queue_values.empty else None
        return {"week": str(pd.Timestamp(week).date()) if week is not None else None, "count": n,
                "median_amount": float(amounts.median()) if not amounts.empty else None,
                "review_queue_rate": queue_rate, "quality": quality}

    current, previous = cohort(current_week), cohort(previous_week)
    channels = []
    if "upi_channel" in frame:
        channel_values = frame["upi_channel"].astype("string").str.strip()
        valid_channels = channel_values.notna() & channel_values.ne("")
        eligible = frame["_week"].isin([current_week, previous_week]) & valid_channels
        current_count = int(((frame["_week"] == current_week) & valid_channels).sum()) if current_week is not None else 0
        previous_count = int(((frame["_week"] == previous_week) & valid_channels).sum()) if previous_week is not None else 0
        for name in sorted(channel_values[eligible].dropna().unique()):
            cur = frame[(frame["_week"] == current_week) & (channel_values == name)] if current_week is not None else frame.iloc[0:0]
            prev = frame[(frame["_week"] == previous_week) & (channel_values == name)] if previous_week is not None else frame.iloc[0:0]
            current_share = len(cur) / current_count if current_count else None
            previous_share = len(prev) / previous_count if previous_count else None
            share_delta = current_share - previous_share if current_share is not None and previous_share is not None else None
            channels.append({"channel": name, "current_share": current_share, "previous_share": previous_share, "share_delta": share_delta})
    return {"current": current, "previous": previous, "undated": undated,
            "channels": pd.DataFrame(channels, columns=["channel", "current_share", "previous_share", "share_delta"])}
