# LogPulse: Predictive Incident Intelligence

A multi-agent system (LangGraph) that reads raw supercomputer logs, finds anomalies, groups them into incidents,
rates how risky each incident is, and recommends what to do. Every claim is backed by a log line you can open.

Built for the Bosch hackathon on the **BGL dataset** (IBM Blue Gene/L, LogHub): 4,747,963 real log lines over 214 days,
64 racks, with labelled failures. No data was generated or simulated.

```
raw logs ─▶ Agent 1 ─▶ Agent 2 ─▶ Agent 3 ─▶ Agent 4 ─▶ Agent 5 ─▶ evidence checker ─▶ report
            parse      detect     group      risk       recommend      │   (problems → repair, max 2 rounds)
                                                            ▲──────────┘
Dashboard (Streamlit) + Advisor (LLM chat that can only answer through 9 tools, and is checked like Agent 5)
```

## Headline results

All numbers are on the **dev-test period** (2005-11-01 06:00 → 2005-12-21, 49.8 days, 158 failure moments).
Everything was tuned on the training period (the first 70% of the time span). The last ~15 days were a **sealed hold-out**,
opened once at the very end: see [Final hold-out results](#final-hold-out-results-opened-once).

| What | Result | Baseline |
|---|---|---|
| Anomaly detection per rack × 5-min window (Agent 2) | **P 0.921 / R 0.982 / F1 0.950** | any error line: F1 0.800; random precision 0.131 |
| Real failures detected (strict rules, failing rack only) | **96.8%** | random alert times: 6.2% |
| Alerts that were right (strict) | **91.6%** | random: 3.6% (25× lift) |
| Operator workload | 20,415 log lines/day → **2.43 incidents/day** | 50.2 rack alerts/day without Agent 3 |
| Incidents that touch a real failure | **94.2%** | 64.8% for "every rack-window with an error" |
| Failures lost between agents | **0%** (96.8% detected → 96.8% inside an incident) | |
| Risk ranking (Agent 4, ordinal AUC for "incident grows") | **0.61** | ML models 0.51–0.57; random bands 0.58 (95th pct) |
| Escalation rate Low / Med / High | 28% / 36% / **52%** | base rate 36% |
| Cause category = first labelled failure (Agent 5) | **92.1%** [86.8, 96.5] | always the majority class: 36.0% |
| Recommendations that pass the independent evidence check | **488 / 488** (2,336 cited lines) | |
| Live replay vs hindsight (Agents 2–4 rerun on data before a cut) | **0** flag mismatches in 3.3 M rack-windows, 425/425 identical incidents and risks | |

**What this does NOT claim.** BGL has very little early signal: in 65% of failures the failing rack logged nothing in the hour
before. So early warning is weak (8.9% of failures warned before they started) and risk is a **ranking aid, not a forecast**.
We say this on purpose instead of hiding it.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                  # 234 pass, 1 skipped with the data; a fresh clone without data/processed: 226 pass, 9 skipped
```

The data is not in the repo (the raw log is 709 MB). Download `BGL.tar.gz` from LogHub
(https://github.com/logpai/loghub, Zenodo link in its README), unpack `BGL.log` into `data/raw/`, then:

```bash
python graph.py --raw-log data/raw/BGL.log --rebuild-agent1 --rebuild   # whole pipeline (parsing the full log takes a while)
python -m streamlit run dashboard/app.py                                 # dashboard on http://localhost:8501
```

The repo ships the small pipeline outputs in `data/outputs/` (incidents, risk, recommendations, scorecards), so the scorecards
can be read without rerunning. The dashboard's evidence panes and the real-data tests need `data/processed/` (made by the run above).

On Windows, run Python with `PYTHONIOENCODING=utf-8`.

### The Advisor chat (optional, needs an LLM key)
The Advisor uses any OpenAI-compatible API with tool calling; the default is Groq.
```bash
export GROQ_API_KEY=...            # PowerShell: $env:GROQ_API_KEY = "..."   never put the key in a file
python -m agents.advisor.chat "Why is INC-0384 High risk and what should I do?"
python -m agents.advisor.chat --as-of 2005-11-18T13:40:00Z "What is happening right now?"
```
Model: `LOGPULSE_LLM_MODEL` (default `openai/gpt-oss-120b`; answers take ~35–75 s). Without a key everything else works and the dashboard says how to set one.

## The agents

### Agent 1: log analyst (`agents/log_analyst/`, `parsers/`, `processing/`, `model/data_prep.py`)
Parses every line into one schema (nothing dropped: 0 parse failures), masks variables, mines **385 message templates** with Drain,
and writes the hand-off files: `logs.parquet` (every line with a log id `L-n`), templates, rack × 5-min and global 1-min windows, a data profile.
- Register/crash dumps were first split into 935 templates (553 numbers-only). Masking them at the source gave 385 templates, 6 numbers-only.
- Rack = the "service" (e.g. `R02` from node `R02-M1-N0-C:J12-U11`). Repeats are flagged (27.8% of lines), never deleted.
- Details: [docs/agent1.md](docs/agent1.md).

### Agent 2: anomaly detector (`agents/anomaly_detector/`, a2-0.5)
- **Signal = suspicious error lines**: error lines minus 105 templates that were harmless on training (≥ 20 lines, < 5% labelled).
  Why: 59.3% of FATAL lines are *not* failures, so severity alone is a poor signal.
- Per-rack robust z-score against the previous 24 h (median / MAD, current window excluded), plus new and rare templates.
- Load-spike gate, merge of nearby windows, 60-min cooldown per rack, alert budget ≤ 6 moments/day chosen on training.
- Every alert carries the observed vs baseline values, top templates and evidence log ids.

| Method (dev-test, per window) | Precision | Recall | F1 |
|---|---|---|---|
| **Agent 2 a2-0.5** | **0.921** | **0.982** | **0.950** |
| Agent 2 a2-0.4 (level-based errors ≥ 3) | 0.641* | 0.855* | 0.733* |
| Any error line | 0.666* | 1.000* | 0.800* |
| Random, same number of windows | 0.131 | | |

\* full test period (before the hold-out was set). a2-0.5 beats a2-0.4 on every train/test split (50/60/70/80%:
F1 0.948/0.959/0.955/0.972 vs 0.626/0.658/0.733/0.785); bootstrap gain +0.224, 95% CI [+0.118, +0.360], better in 100% of resamples.

**Strict incident-level scoring** (an alert counts only on the failing rack, from 60 min before until the failure ends):

| | Alert moments/day | Detected | Warned early | Alerts right | Median warning |
|---|---|---|---|---|---|
| **Agent 2** | 3.16 | **96.8%** | 8.9% | **91.6%** | 45.8 min |
| Same alerts at random times (20 runs) | 3.16 | 6.2% | 5.7% | 3.6% | 33.5 min |

### Agent 3: correlator (`agents/correlator/`, a3-0.1)
Groups every flagged window (12,229, including the ones the cooldown kept quiet) into incidents: racks within 60 min of each other
(gap chosen on training). Inside an incident, suspicious lines become **threads** (one per template). The origin is the earliest
suspicious line; if several racks start in the same second it says "simultaneous" instead of inventing a root rack.

| Test period | Incidents | Alerts per incident | Purity | Coverage | Split |
|---|---|---|---|---|---|
| **Agent 3** | 142 | **19.6** | **94.4%** | **97.2%** | **0%** |
| No correlation | 2,790 | 1 | 93.2% | 93.9% | 61.7% |

488 incidents over the whole log; 51% hit more than one rack. A human audit of random and "no failure nearby" incidents found real
anomalies the labels don't mark (link-card over-temperature, job launches failing on all 64 racks), not grouping errors.

### Agent 4: risk (`agents/risk/`, a4-0.2) — transparent, not ML
Decides 5 minutes after an incident starts, using only what is known then.
- **Impact now:** racks hit in the first window → single / multi (2–7) / wide (≥ 8).
- **Escalation hints:** several racks failing in the same second (37% escalated vs 23% without, on training); the same rack had an incident in the last 6 h.
- **Matrix** (chosen on training): no hint → Low / Low / Med; a hint → Med / Med / High. Every risk quotes its reasons with training rates.
- **Live updates:** as more racks are hit, the risk follows the same matrix (status, not prediction).

| Dev-test (121 incidents) | Low | Med | High |
|---|---|---|---|
| Incidents | 60 | 28 | 33 |
| Escalated (lasted ≥ 30 min or spread to new racks) | 28% | 36% | **52%** |
| Median racks | 1 | 3 | 64 |

- Ordinal AUC **0.61**; High − Low = +23 points, 95% CI [+3, +45]. Logistic regression reached 0.56, gradient boosting 0.51.
- 61% of escalations flagged Med/High at the first decision, **77% by the incident's end** (live upgrades).
- **Low means "later", never "hidden"**: 93–94% of incidents in every band touch a real failure, so the dashboard shows all of them.

### Agent 5: recommender + evidence checker (`agents/recommender/`, a5-0.1)
- A **playbook** of 10 cause categories written from what the BG/L messages mean (power/thermal, interconnect, memory/CPU, Lustre file
  system, control network, Ethernet, job config, compute↔I/O node, job abort, kernel crash), each with owner, meaning, likely cause and actions.
- The main category is the earliest cause thread, with a **hardware-before-symptom** rule: a machine check before a job abort makes
  memory/CPU the cause (chosen on training: 77% → 98%).
- Every fact is a **claim with a log id**. An **independent checker** re-reads `logs.parquet`: the line exists, is on the incident's racks,
  inside its time, counts are recounted, a precursor really comes first, and the text names nothing that no claim backs.
- Problems loop back in the graph: round 1 rebuilds, round 2 drops failing claims, then the final check.

| Main category = first labelled failure | Training | **Dev-test** |
|---|---|---|
| Agent 5 | 98.2% | **92.1%** [86.8, 96.5] |
| Without the hardware-before-symptom rule | 77.3% | 70.2% |
| "Most lines" rule instead of "earliest" | 70.7% | 60.5% |
| Always the majority category | 44.7% | 36.0% |

Graded against BGL alert tags (all 41 tags mapped by hand to categories). Only the category can be graded: BGL has no fix records,
so whether the actions are right cannot be measured from the data.

### Advisor (`agents/advisor/`)
- **9 tools** (list/get incidents, evidence, log search, top templates, similar past incidents, rack history, metrics, `check_answer`).
- **Replay-safe**: with an "as of" clock the tools only show what was known then (no future incidents, risk, racks or log lines).
- **Chat**: the LLM must answer through the tools; its answer is checked: incident ids exist and are visible at the clock, every log id /
  rack / node is backed, and **every number appears in a tool result** (no invented probabilities). Failed checks go back to the model
  up to 2 times; if it still fails, the answer is shown **flagged**, never hidden.
- **Live test** (Groq, `openai/gpt-oss-120b`): questions about INC-0384, a replay question at 13:35 and a monthly question were all
  verified; in replay it reported Med on 5 racks and nothing from the future; when the tools could not answer, it said so.
  The live test found three problems that are now fixed and tested: an invented percentage, ids written with Unicode hyphens that
  slipped past the id check, and a replay leak (the saved priority came from the final risk).
- **Limit**: the checks back ids and numbers, not every sentence. The tool calls are shown with each answer so they can be verified.

### Dashboard (`dashboard/`)
Incident queue (all incidents, risk shown as colour + word), incident detail (actions, reasons, threads, cited log lines),
**replay clock** (watch INC-0384 go from Med to High at 2005-11-18 13:40), system activity, scorecards, pipeline trace, Ask the Advisor.
See [dashboard/README.md](dashboard/README.md).

## End-to-end funnel (dev-test, 158 failure moments)

| Step | Share of real failures |
|---|---|
| Agent 2 alerted on the failing rack | 96.8% |
| Inside an Agent 3 incident | 96.8% |
| Incident rated Med or High at the start | 48.7% |
| Med or High by the incident's end | 58.9% |
| Rated High | 27.8% |

| What each stage adds | Items/day | Failures covered | Items on a real failure |
|---|---|---|---|
| No pipeline: rack-windows with an error line | 102.5 | 100% | 64.8% |
| Agent 2: rack alerts | 50.2 | 96.8% | 91.6% |
| + Agent 3: incidents | **2.43** | **96.8%** | **94.2%** |
| + Agent 4: High + Med only | 1.23 | 48.7% | 93.4% |

Time to notice: first alert median **2.4 min** after a failure starts (90% within 4.6 min).

## Final hold-out results (opened once)

| Hold-out (2005-12-21 → 2006-01-04, 14.7 days, 22 failure moments) | Hold-out | Baseline on the hold-out | Dev-test (for comparison) |
|---|---|---|---|
| Agent 2 window P / R / F1 | **1.000 / 1.000 / 1.000** (320 anomalous of 270,400 windows) | any error line 0.941 / 1.000 / 0.970; random precision 0.161 | 0.921 / 0.982 / 0.950 |
| Strict: detected / alerts right | **100% / 100%** | random times 1.3% / 0.8% | 96.8% / 91.6% |
| Strict: warned early | 0% | random 1.1% | 8.9% |
| Agent 3: incidents, purity, coverage, split | 21, 95.2%, **100%**, 0% | | 142*, 94.4%*, 97.2%*, 0%* |
| Agent 4 escalation Low / Med / High (n = 10 / 8 / 3) | 20% / 25% / 33% (ordered) | base rate 24% | 28% / 36% / 52% |
| Agent 4 ordinal AUC; High − Low | 0.56; +13 pts, 95% CI [−40, +89] | random ≈ 0.5 | 0.61; +23 pts [+3, +45] |
| Agent 4 escalations at Med/High: first decision → by the end | 60% → **100%** | | 61% → 77% |
| Agent 5 category = first labelled failure | **95.2%** [85.7, 100] | always memory/CPU: 61.9% | 92.1% (majority 36.0%) |
| Pipeline: failures inside an incident, lost between agents | **100%**, 0% | | 96.8%, 0% |
| Operator workload | 3,229 log lines/day → **1.43 incidents/day**, 100% on a real failure | 23.2 error windows/day, 94.1% | 2.43/day, 94.2% |
| Time to notice (first alert after failure start) | median 3.0 min, 90% within 4.4 min | | 2.4 min, 4.6 min |

\* Agent 3 dev-test values are the full test period.

**How to read it.** Opened once (2026-12-08, logged in `data/outputs/holdout_log.json`) after every agent was frozen; nothing was
tuned on it. Detection, grouping and cause categories held up or improved. But the hold-out is a **quieter, easier period**: the
plain "any error line" rule already reaches F1 0.97 there (0.80 on dev-test), so Agent 2's perfect score adds less over the baseline
than on dev-test. Agent 4 is the weak part, as expected: bands stay ordered, but with 21 incidents the uncertainty is huge (CI −40 to
+89 points) and AUC is 0.56, so risk stays a triage aid, not a forecast. No failure was warned before it started. Agents 2 and 3 were
scored on this period once before the hold-out was set, so for them it is not completely fresh. The pipeline funnel counts 23 failure
moments because its period ends 5 minutes later (to include incidents decided at the very end); the strict scorer counts 22.

## Honest evaluation
- **Time split, never shuffled.** Train = first 70% (to 2005-11-01 06:00). Dev-test to 2005-12-21. **Hold-out** 2005-12-21 → 2006-01-04,
  opened exactly once at the end (results above), sealed in code until then: only `python -m evaluation.score_holdout --final "reason"` scores it, each opening is logged, and a test fails if other code names it.
- **Labels are for scoring only.** Detectors, correlator, risk and recommender never read them (checked by static tests and by
  flipping all labels and getting identical output). The one exception is Agent 2's harmless-template list, learned on training labels only.
- **Baselines everywhere**: random times, majority class, naive error count, ML alternatives. Strict rules are used for headline numbers.
- **Known limits**: the dev-test period was looked at while building, so treat it as slightly optimistic; Agents 2–3 were scored on the
  full test period before the hold-out existed; 9 Agent 5 misses on dev-test were seen and deliberately **not** fixed (that would be tuning on it).

## Tests
`python -m pytest -q` → **234 passed, 1 skipped**. Highlights:
- Planted synthetic worlds with known answers for every agent (e.g. 8 planted cases for Agent 2, 11 planted evidence errors the checker must catch).
- **No-future-data tests**: cutting the data at each decision time gives identical decisions; replay views hide what wasn't known yet.
- **No-label tests**: static checks plus flipped labels → identical output.
- Real-data regression tests (skip when the data is missing).
- **Mutation checks**: planted bugs per component, all caught (Agent 2 5/5, Agent 3 5/5, Agent 4 7/7, Agent 5 11/11, dashboard 5/5, Advisor tools 11/11).
- The Advisor chat is tested with a scripted fake model (no network), and was tested live against Groq.

## Repository layout
| Path | What |
|---|---|
| `graph.py` | the LangGraph pipeline (`python graph.py`) |
| `agents/` | Agents 1–5 and the Advisor ([agents/README.md](agents/README.md)) |
| `evaluation/` | every scorecard, baseline and the sealed hold-out ([evaluation/README.md](evaluation/README.md)) |
| `dashboard/` | Streamlit app and its testable data layer |
| `parsers/`, `processing/`, `ingestion/`, `config/`, `common/` | Agent 1's parsing and template mining |
| `model/` | teammate's data prep and the GBM predictor candidate (tested, not used: ROC AUC 0.52) |
| `data/outputs/` | pipeline outputs and scorecards (small files only) |
| `tests/` | the test suite |
| `CLAUDE.md` | full project notes: every decision with its date and reason |
| `notebooks/` | EDA notebook |

## Data
BGL from LogHub: Oliner & Stearley, "What Supercomputers Say: A Study of Five System Logs", DSN 2007; LogHub (He et al., 2023).
