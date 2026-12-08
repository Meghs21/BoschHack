# Milestone 2: what we show for each point

Data: BGL, 4.75 M lines, Jun 2005 to Jan 2006. Training = the first 70% of the time span, test = the last 30% (1 Nov 2005 to 4 Jan 2006).
Labels are used **only to score** the results. The agents never see them.

## 1. "Build the Log Analysis Agent"

LangGraph graph (`graph.py`): **Agent 1 (log_analyst)** → check → **Agent 2 (anomaly_detector)** → report.

| Agent 1 output (`data/processed/`) | What it holds |
|---|---|
| logs.parquet | 4,747,963 cleaned lines: rack, node, level, template_id, is_error, is_repeat. 0 parse failures |
| templates.parquet / .csv | 385 templates (935 before register dumps were masked): pattern text, count, first seen, example |
| windows_5m_rack.parquet | 5-minute counts per rack (the input to Agent 2) |
| windows_1m_global.parquet | 1-minute counts for the whole system (for the dashboard) |
| failure_episodes.parquet | 8,229 failure episodes, built from labels and used for scoring only |
| profile.json | data profile, episode-gap sweep, daily-cycle check, definitions |

Today's fixes to Agent 1's files: `is_repeat` was broken (only 4 lines flagged), and the real figure is **27.8%** of lines. Alert lines repeat **52%** of the time, against 26% for normal lines. Three files were missing (templates, 1-minute windows, profile), so I built them. 116k lines with no midplane are now marked `UNKNOWN`.
Command: `python -m agents.log_analyst.complete_handoff`

## 2. "Detect unusual patterns and error spikes" (Agent 2, a2-0.5)

For each rack, every 5-minute window is compared with the **previous 24 h of that rack** using a robust z-score. The signals are:
- **suspicious errors**: error lines whose message type (template) was *not* routinely harmless in training. BGL marks many normal lines FATAL, so we judge by what the message says, not by its severity, which is what our EDA showed.
- **new templates** and **rare templates**.
Then: load-spike gate, merging, a 60-min cooldown, and an alert budget set on training data only.

**Anomaly detection per window (test period, 3,625 anomalous windows):**
| | Precision | Recall | F1 |
|---|---|---|---|
| **Agent 2 a2-0.5** | **0.927** | **0.983** | **0.954** |
| Agent 2 a2-0.4 (counted FATAL/ERROR levels) | 0.641 | 0.855 | 0.733 |
| Any error line | 0.666 | 1.000 | 0.800 |
| Random | 0.133 | | |

**Incidents, strict rules (same rack, ≤ 60 min before or during):** 97% of failures detected, 93% of alerts right (random: 3%), 2.8 alert moments/day.
Honest note: the harmless list is learned from *training* labels (semi-supervised). It never sees the test period.

## 3. "Identify early warning signals with evidence"

`python -m evaluation.early_warnings` → `data/outputs/early_warnings.md` / `.json` (these use the looser 120-min, any-rack rules; the 5 examples shown are all on the same rack)

- Strict rules: **8% of failures** got a warning on the same rack before they started, against 4% for random alerts (2×). This is weak: in 65% of failures the rack logged nothing in the hour before. Prediction is Agent 4's job.
- Each warning comes with evidence: the rack, which signal jumped, the observed value vs normal, the z-score, the top templates and **real log IDs with the log lines**.
- Example: on 26 Nov 2005 at 22:45, rack R00's error ratio went from 0 to 0.4 (z = 8), with "ciod: Error reading message prefix … Link has been severed" on many nodes. That was **115 minutes before** the APPSEV failure on R00–R03.

Do not sell the lead time. Sell the evidence, and the fact that warnings hit 2× as often as random.

## 4. Do we need a trained ML model? (teammate's gradient-boosting predictor, tested)

`python -m evaluation.run_predictor` (two fixes applied: rarity is judged on past data only, and no labels are used at prediction time). The model was trained on 251k rack-windows with 8.9k failure-starts. It is scored on the same test period as Agent 2, with the same number of alerts (233). The rules here are the looser ones (any rack, up to 120 min before), the same for every row:

| Test period, per failure moment | Precision | Recall | Caught early | False alarms/day |
|---|---|---|---|---|
| **Agent 2 (robust z, no training)** | **0.755** | **0.935** | **0.405** | **0.88** |
| GBM predictor (supervised) | 0.657 | 0.806 | 0.376 | 1.24 |
| Simple rule: 15-min error count | 0.767 | 1.000 | 0.430 | 0.93 |

- When asked to predict "will a failure *start* on this rack in the next 60 min?", the model scores ROC AUC **0.52**, which is coin-flip level. On BGL the logs carry almost no signal *before* a failure begins.
- Its most important inputs are log volume and system-wide counts (all near zero). It mostly fires when errors are already rising across the system, which is what Agent 2 and the simple rule already catch.
- What we learned: on BGL, a supervised model does not beat a simple, explainable statistical detector, and one honest test showed it. We keep Agent 2 as the detector. The GBM stays as the Day-2 predictor, to be retested on data that has real precursors (OpenStack / simulator).
