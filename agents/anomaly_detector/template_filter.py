"""Step 0b (a2-0.5): learn which ERROR/FATAL templates are routinely harmless, from the TRAINING period only.

BGL marks many lines FATAL that are normal (59% of FATAL lines carry no anomaly label), so counting
error *levels* gives false alarms. The EDA notebook's advice: judge by what the message says (template),
not by its severity. A template is "harmless" when, in training, it appeared >= harmless_min_count times as an
error line and < harmless_max_share of those lines were labelled anomalous.

This is the ONLY place in Agent 2 that reads labels, and only rows before the train/test split (semi-supervised).
The detector itself receives just the list of template IDs.
"""
from __future__ import annotations

import polars as pl

from .config import Config


def learn_harmless(logs: pl.LazyFrame, split, cfg: Config) -> pl.DataFrame:
    return (logs.filter(pl.col("parse_ok") & pl.col("is_error") & (pl.col("ts") < split))
            .group_by("template_id")
            .agg(pl.len().alias("train_error_lines"), pl.col("is_alert").mean().round(4).alias("train_anomaly_share"),
                 pl.col("message").first().alias("example"))
            .filter((pl.col("train_error_lines") >= cfg.harmless_min_count)
                    & (pl.col("train_anomaly_share") < cfg.harmless_max_share))
            .sort("train_error_lines", descending=True)
            .collect())
