"""Re-mine templates on the existing hand-off without re-parsing the 743 MB raw log.

    python -m agents.log_analyst.remine_templates [--data data/processed]

Why: the first parse masked 0x-hex and plain numbers but not register dumps ("lr:003625f0", "12:28244842",
"r08=..."), so Drain split one dump format into ~550 numbers-only templates (935 templates in all).
The BGL masks in config/dataset_configs.py now cover them, so a fresh parse gives the same result as this.

Steps (low memory: works on the ~358k DISTINCT messages, not 4.7M lines):
1. mask every distinct message with the team's Masker, run Drain (TemplateExtractor) on the distinct masked texts
2. template ids T1, T2 ... in order of first appearance in the log
3. rewrite logs.parquet template_id row group by row group
4. rebuild templates.parquet/csv (Drain text), windows_5m_rack.parquet, windows_1m_global.parquet
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from config.dataset_configs import get_config
from processing.event_extractor import Masker, TemplateExtractor


def mine(data: Path) -> tuple[dict, dict]:
    """message -> template id, template id -> template text."""
    u = (pl.scan_parquet(data / "logs.parquet").filter(pl.col("parse_ok"))
         .group_by("message").agg(pl.col("ts").min().alias("t"), pl.col("line_no").min().alias("l"))
         .sort("t", "l").collect())
    msgs = u["message"].fill_null("").to_list()
    masker = Masker(get_config("bgl"))
    masked = [masker(m) for m in msgs]
    ex = TemplateExtractor()
    distinct = list(dict.fromkeys(masked))
    ex.fit(distinct)
    tpl_of = {m: ex.assign(m)[1] for m in distinct}
    tid_of_tpl: dict = {}
    msg2tid = {}
    for msg, m in zip(msgs, masked):                      # msgs are in first-appearance order
        tpl = tpl_of[m]
        tid = tid_of_tpl.setdefault(tpl, f"T{len(tid_of_tpl) + 1}")
        msg2tid[msg] = tid
    return msg2tid, {v: k for k, v in tid_of_tpl.items()}


def rewrite_logs(data: Path, msg2tid: dict) -> None:
    path, tmp = data / "logs.parquet", data / "logs.tmp.parquet"
    src = pq.ParquetFile(path)
    schema = src.schema_arrow
    col = schema.get_field_index("template_id")
    rows = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as out:
        for i in range(src.num_row_groups):
            t = src.read_row_group(i)
            s = pl.from_arrow(t.column("message")).fill_null("")
            new = s.replace_strict(msg2tid, default=None, return_dtype=pl.Utf8)
            ok = pl.from_arrow(t.column("parse_ok"))
            old = pl.from_arrow(t.column("template_id"))
            new = pl.select(pl.when(ok).then(new).otherwise(old)).to_series()
            assert new.filter(ok).null_count() == 0, "message without template"
            t = t.set_column(col, "template_id", new.to_arrow().cast(schema.field("template_id").type))
            out.write_table(t)
            rows += t.num_rows
    src.close()
    del src
    gc.collect()
    assert rows == pq.ParquetFile(tmp).metadata.num_rows
    os.replace(tmp, path)


def write_templates(data: Path, text: dict) -> int:
    t = (pl.scan_parquet(data / "logs.parquet").filter(pl.col("parse_ok"))
         .group_by("template_id")
         .agg(pl.col("message").first().alias("example_message"), pl.len().alias("count"),
              pl.col("ts").min().alias("first_seen"), pl.col("is_alert").mean().round(4).alias("alert_share"))
         .sort("count", descending=True).collect())
    t = (t.with_columns(pl.col("template_id").replace_strict(text, default="").alias("template"))
          .select("template_id", "template", "count", "first_seen", "example_message", "alert_share"))
    t.write_parquet(data / "templates.parquet")
    t.write_csv(data / "templates.csv")
    return t.height


def windows_5m_rack(data: Path, minutes: int = 5) -> int:
    """Same definitions as model/contract.py windows_frame (new_templates = first occurrence in the WHOLE log)."""
    lz = pl.scan_parquet(data / "logs.parquet").filter(pl.col("parse_ok") & pl.col("ts").is_not_null())
    old = pl.read_parquet(data / "windows_5m_rack.parquet")
    first = lz.group_by("template_id").agg(pl.col("line_no").sort_by("ts", "line_no").first().alias("first_line"))
    tpl_cols = ["unique_templates", "new_templates"]          # the only window columns that depend on template ids
    w = (lz.join(first, on="template_id")
         .with_columns(pl.col("ts").dt.truncate(f"{minutes}m").cast(old.schema["ts"]).alias("ts"),
                       (pl.col("line_no") == pl.col("first_line")).cast(pl.Int64).alias("new"))
         .group_by("rack", "ts")
         .agg(pl.len().cast(pl.Int64).alias("_total"),
              pl.col("template_id").n_unique().cast(pl.Int64).alias("unique_templates"),
              pl.col("new").sum().alias("new_templates"))
         .collect())
    out = old.drop(tpl_cols).join(w, on=["rack", "ts"], how="left", validate="1:1")
    assert out["_total"].null_count() == 0 and (out["_total"] == out["total"]).all(), "window grid changed"
    out = out.drop("_total").select(old.columns)
    out.write_parquet(data / "windows_5m_rack.parquet")
    return out.height


def main(data: Path) -> dict:
    before = pl.scan_parquet(data / "logs.parquet").select(pl.col("template_id").n_unique()).collect().item()
    msg2tid, text = mine(data)
    rewrite_logs(data, msg2tid)
    from .complete_handoff import windows_1m_global
    out = {"templates_before": before, "templates_after": write_templates(data, text),
           "windows_5m_rack": windows_5m_rack(data), "windows_1m_global": windows_1m_global(data)}
    for name in ("profile.json", "agent1_profile.json"):
        p = data / name
        if p.exists():
            prof = json.loads(p.read_text(encoding="utf-8"))
            for k in ("templates", "n_templates"):
                if k in prof:
                    prof[k] = out["templates_after"]
            p.write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    print(main(Path(ap.parse_args().data)))
