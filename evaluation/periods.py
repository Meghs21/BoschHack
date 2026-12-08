"""Time periods for scoring. ONE place, used by every evaluation script.

    train     data start  -> split (70% of the span, 2005-11-01 06:00)  : learning (harmless list, Agent 4 training)
    dev-test  split       -> HOLDOUT_START                               : all development scoring and tuning
    hold-out  HOLDOUT_START -> data end (2006-01-04 16:00)               : SEALED, scored once at the end

The hold-out was set on 2026-12-07, before Agent 4 was built: last ~15 days, 22 failure moments (strict rules).
10 days had only 18, so one miss would move recall by 5.5 points. Agents still PROCESS the hold-out
(they read no labels); only scoring is restricted. Only evaluation/score_holdout.py may score it.
Honest caveat: Agents 2 and 3 were scored on the whole test period before this date, so the hold-out is
fully fresh only for Agent 4 onwards and for any later change to Agents 1-3.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

HOLDOUT_START = datetime(2005, 12, 21, tzinfo=timezone.utc)


def dev_end(data_end: datetime) -> datetime:
    """End of the development test period: never later than the hold-out start."""
    if data_end.tzinfo is None:
        data_end = data_end.replace(tzinfo=timezone.utc)
    return min(data_end, HOLDOUT_START)


def train_split(windows: Path = Path("data/processed/windows_5m_rack.parquet"), train_fraction: float = 0.7,
                window_min: int = 5) -> tuple[datetime, datetime]:
    """(split, last window) - same rule as Agent 2: train_fraction of the span, rounded down to a whole window."""
    import polars as pl
    w = pl.read_parquet(windows, columns=["ts", "rack"]).filter(pl.col("rack") != "UNKNOWN")
    t0, t1 = w["ts"].min(), w["ts"].max()
    step = timedelta(minutes=window_min)
    return t0 + int((t1 - t0) / step * train_fraction) * step, t1
