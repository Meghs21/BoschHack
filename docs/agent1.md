# LogPulse Agent 1: log analysis + early-warning model (BGL, OpenStack)

Parses raw logs into one shared schema, extracts event templates, and trains/evaluates a failure-warning model
on BGL. Hadoop can be added later by writing one `DatasetConfig` plus a small parser subclass.

## Quick start (your laptop)

```bash
pip install -r requirements.txt           # pyarrow is REQUIRED (Parquet hand-off); drain3 is optional
python -m pytest -q                        # should pass (the Drain3 test is skipped if drain3 is missing)

# 1) Smoke test on SYNTHETIC data (proves your install works; numbers are meaningless)
python run.py synth --out data/raw/synthetic_bgl.log
python run.py all --input data/raw/synthetic_bgl.log --data data/processed --out outputs/synth

# 2) Real BGL: first a 200k-line slice, then the whole file
python run.py all --input /path/to/BGL.log --max-lines 200000 --data data/processed --out outputs/bgl200k   # rough version first
python run.py all --input /path/to/BGL.log --data data/processed --out outputs/bgl                          # full data, same columns

# 3) Agent 1 on its own (full schema + JSON/CSV exports + plots), any supported dataset
python run.py agent1 --input data/raw/samples/OpenStack_2k.log --out outputs/openstack
```

`parse` and `train` can also be run separately (`python run.py parse ...`, `python run.py train ...`), so you
re-parse only when the masks/Drain settings change.

## Hand-off files for the other agents (`data/processed/`)

`python run.py parse ...` (also run by `all`) writes exactly these files; the column names are the contract, so if
someone needs a different name, change it in `model/contract.py` once instead of patching consumers.

| File | Content |
|---|---|
| `windows_5m_rack.parquet` | one row per 5-min window per rack: `ts` (UTC), `rack`, `total`, `errors`, `unique_templates`, `new_templates`, `error_ratio`, `alerts`. Empty windows are omitted. |
| `windows_1m_global.parquet` | same columns, 1-minute windows, `rack = "ALL"` |
| `logs.parquet` | one row per line: `log_id` (`L-<line_no>`), `ts`, `rack`, `node`, `component`, `level`, `template_id`, `is_error`, `is_alert`, `label`, `message`, `parse_ok`, `is_repeat`, `line_no`, `ts_epoch` |
| `failure_episodes.parquet` | EVALUATION ONLY: `episode_id`, `start`, `end`, `alert_lines`, `main_rack`, `main_category`, `sample_log_ids` (+ `n_racks`, `duration_min`) |
| `profile.json` | dataset summary, `episode_gap_min`, `episode_scope`, `daily_cycle.has_daily_cycle`, column `definitions` |
| `templates.parquet/.csv` | `template_id`, `template`, counts, example message |

Rules: `label` and `is_alert` (and `alerts`) are for evaluation only, never detector inputs. `errors` = ERROR/SEVERE/FATAL/FAILURE.
`new_templates` = templates whose first occurrence in the whole log falls in that window. Failed lines stay in `logs.parquet`
with `parse_ok = false` and a null `ts`/`template_id`. `store.py` gives DuckDB helpers: `get_logs`, `get_window_metrics`,
`top_templates`, `get_episode` (`pip install duckdb`, set `LOGPULSE_PROCESSED` if the files are elsewhere).

Quick check (polars):
```python
import polars as pl
w = pl.read_parquet("data/processed/windows_5m_rack.parquet")
assert {"ts","rack","total","errors","unique_templates","new_templates"} <= set(w.columns) and str(w["ts"].dtype).startswith("Datetime")
```

## What each module does

| Module | Purpose |
|---|---|
| `config/dataset_configs.py` | Per-dataset line regex, timestamp recipe, severity map, masking rules, label rules |
| `common/schema.py` | The shared event schema (one row per log line, nothing dropped) |
| `parsers/` | `BaseParser` + `BGLParser`, `OpenStackParser`. One line in, one record out; never raises |
| `ingestion/log_loader.py` | Streaming reader (.log/.txt/.gz), dataset auto-detection, chunked DataFrames, evidence lookup |
| `processing/cleaner.py`, `normalizer.py` | Encoding/whitespace cleaning, duplicate FLAGGING, severity and UTC-epoch normalisation |
| `processing/event_extractor.py` | Masking, Drain3 (or built-in MiniDrain), stable event ids via a registry, `<*>` parameter extraction |
| `analytics/log_statistics.py` | Descriptive stats, per-window counts, plots (no anomaly decisions) |
| `agent1.py` | `run_agent1()` + `Agent1Result`: the interface other agents call |
| `model/data_prep.py` | Streaming parse of the FULL BGL file into a compact table |
| `model/contract.py` | Writes/reads the hand-off Parquet files above |
| `store.py` | DuckDB query helpers over the hand-off files |
| `model/episodes.py` | Groups dataset alert lines into failure episodes (30 quiet minutes ends one) |
| `model/features.py` | Causal rack x 5-min feature grid, targets, "episode in progress" masks |
| `model/detector.py` | Day-1 robust-z detector with load-spike suppression, anomalies with evidence |
| `model/predictor.py` | Gradient-boosting predictor, time-ordered split, threshold on validation |
| `model/evaluate.py` | Episode-level precision / recall / lead time / false alarms per day |
| `model/pipeline.py`, `charts.py` | Orchestration, `day1_findings.md`, the 4 checkpoint charts |

## How the model works

* **Target:** does a failure episode START on this rack within the next 60 minutes? Predicted every 5 minutes per rack.
* **Features (all causal, 21 of them):** errors, warnings, rare and brand-new templates over the last 15 min / 60 min,
  distinct templates, time since the rack last logged, whole-system context, and robust z-scores against the rack's own previous 24 h.
  **Labels are never features.** `tests/test_pipeline.py` checks that deleting future logs does not change any earlier feature.
* **Rows the model may warn on:** racks that are not already failing and logged something in the last hour.
  Episodes on racks that were silent beforehand are reported as "not scorable".
* **Split (by time, never shuffled):** first 70% = train (80% fit / 20% validation, a one-hour gap between), last 30% = test.
  The number of boosting rounds and the alert threshold are chosen on validation only. Rare-template statistics come from the train period only.
* **Alert rule:** score >= threshold; after an alert the rack is silent for an hour. The threshold maximises episode-level F1
  subject to `--fa-budget` false alarms per day (default 3).
* **Compared against** (same protocol): (a) a naive "errors in last 15 min >= k" rule, (b) the Day-1 robust-z detector, with and without spike suppression.

## Reading the results (`outputs/<name>/`)

* `day1_findings.md` auto-written summary; edit it into your Day-1 story.
* `metrics.json` all numbers. Look at `test.gbm_predictor` vs `test.naive_error_count`.
  Key fields: `recall_scorable`, `precision`, `precision_lift` (vs chance), `median_lead_min`, `false_alarms_per_day`.
* `anomalies.json` early-warning anomalies with `evidence` log ids and raw messages. `suppressed_load_spikes.json` are the ignored traffic spikes.
* `risk_alerts.csv` test-period alerts with risk level and a plain-language "why" (the features furthest above normal).
* `precursor_templates.csv` templates over-represented in the hour before failures (train period only).
* `charts/` the four checkpoint charts. `episodes.csv` the failure episodes. `model.joblib` the trained model.

**The bar to beat is the naive rule.** If the predictor does not beat it on the real test period, say so honestly and
build the story on evidence, explanations, lead time and the load-spike result instead.

## Knobs

`--sim-th 0.4/0.6` fewer/more templates (aim for roughly 100-400). Add masks in `config/dataset_configs.py` when one message
shows up as many near-identical templates. `--gap-min`, `--scope rack|global`, `--horizon-min`, `--fa-budget`, `--no-robust-z` (faster).
Check `outputs/*/metrics.json -> episodes` first: tens to a few hundred episodes is healthy; a handful means your gap is too long.

## What was and was not verified (honest status)

* Verified on the real LogHub 2k samples: all 2000 BGL and 2000 OpenStack lines parse, and level, component and message equal LogHub's own parse.
  BGL template grouping vs LogHub's templates: purity 0.985, completeness 1.0 (built-in MiniDrain).
* Tested on SYNTHETIC BGL-format data only (a 632k-line, 64-rack file ran in about 50 s using about 1.3 GB). **The full real BGL file has NOT been run yet.**
  No metric in this repo is a result on real data.
* Parquet files, the polars check and `store.py` were run and tested on synthetic-data output (30 tests).
* Not run in the build sandbox: the Drain3 backend (`pip install drain3` then use `--backend drain3`), `api/main.py` (needs `fastapi`).
* Timestamps: BGL epoch is treated as UTC; OpenStack has no time zone, so UTC is assumed and flagged by `ts_quality="assumed_utc"`.
* `SEVERE -> ERROR` and `FAILURE -> FATAL` are assumptions; the raw level is always kept in `severity_raw`.
* Exact duplicate lines are flagged (`is_duplicate`), not removed, because repeated lines can be the storm signal itself.
