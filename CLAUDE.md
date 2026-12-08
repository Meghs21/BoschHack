# LogPulse: project memory (architecture, decisions, metrics)

Bosch hackathon "LogPulse – Predictive Incident Intelligence". A multi-agent system (3–5 agents, LangGraph) that ingests
historical logs, detects anomalies, correlates events, predicts failures and recommends actions.
Deliverables: a working prototype, a dashboard, predictions with explanations, and a ≤5-minute pitch.

**Keep this file current.** Each time a decision is made or a number changes, update the matching section and
add a line to the Decision log (with the date). Numbers here must match `data/outputs/`. If they don't, rerun and fix this file.

## Rules everyone follows
- **Labels are for scoring only.** BGL labels (`label`, `is_alert`, `alerts`, `alert_share`, `failure_episodes`) are read
  only by `evaluation/` and by the supervised predictor's *training* step. Detectors and features never read them.
- **Past-only features.** Baselines, rarity and z-scores use only data *before* the current window.
- **Time split, never shuffled.** The first 70% of the time span is training (3 Jun → 1 Nov 2005 06:00 UTC). The last 30% is
  the test period (1 Nov 2005 → 4 Jan 2006, 64.4 days). All tuning happens on training, or on a validation slice inside it.
- **Slides only use the strict scoring rules** (see Metrics). Never report plain accuracy: 99.5% of windows are normal.
- On Windows, run Python with `PYTHONIOENCODING=utf-8` (polars tables otherwise crash on cp1252).
- No Claude/AI co-author lines or footers in commits or PRs.

## Architecture

```
raw logs ─▶ Agent 1 ─(ok)─▶ Agent 2 ─(anomalies)─▶ Agent 3 ─(incidents)─▶ Agent 4 risk ─▶ Agent 5 recommender ─▶ checker ─(clean / 2 repairs)─▶ report ─▶ END
                └─(error)─▶ report   └─(quiet)─▶ report   └─(none)─▶ report                        ▲               │
                                                                                                    └─(problems)────┘
Advisor tools (agents/advisor/tools.py) are ready; the LLM chat that calls them needs an API key (none on this machine yet)
```
- `graph.py`: LangGraph `StateGraph(LogPulseState)`. `trace` is an `Annotated[list, operator.add]`, so every node appends
  what it did. The conditional edge `after_agent1` skips Agent 2 if Agent 1 failed. `report` writes `data/outputs/run_summary.json`.
  Run: `python graph.py` (cached) · `--rebuild` (rerun Agent 2) · `--raw-log data/raw/BGL.log --rebuild-agent1`.
- `store.py`: DuckDB views over the hand-off files: `get_logs`, `get_window_metrics`, `top_templates`, `get_episode`
  (env `LOGPULSE_PROCESSED`, default `data/processed`). This is the evidence lookup for later agents and the dashboard.

### Agent 1: log analyst (`agents/log_analyst/`, parsers in `parsers/`, `model/data_prep.py`)
Parses → masks variables → mines templates (Drain3/MiniDrain) → writes the hand-off files in `data/processed/`:

| File | Content |
|---|---|
| logs.parquet | 4,747,963 lines: log_id `L-n`, ts (UTC), rack, node, midplane, level, component, template_id, message, is_error, is_repeat, parse_ok, line_no, label/is_alert (scoring only) |
| templates.parquet/.csv | 385 templates (Drain text with `<*>`, ids T1… in order of first appearance): count, first_seen, example_message, alert_share (exploration only) |
| windows_5m_rack.parquet | per rack × 5 min: total, errors, unique_templates, new_templates, error_ratio, alerts (scoring only) |
| windows_1m_global.parquet | whole system × 1 min (rack = "ALL"), for the dashboard |
| failure_episodes.parquet | 8,229 rack episodes built from labels (30-min quiet gap per rack). **Scoring only** |
| profile.json / agent1_profile.json | data profile, episode-gap sweep, daily-cycle check, definitions |

Definitions: rack = "service" (e.g. R02 from node `R02-M1-N0-C:J12-U11`). errors = level ∈ {ERROR, SEVERE, FATAL, FAILURE}.
is_repeat = same node and same message as that node's previous line (flagged, never deleted).
`agents/log_analyst/complete_handoff.py` fills in or repairs the hand-off. The Agent 1 graph node runs it on **every** run:
it repairs only what is missing or broken, and after a re-parse (`--rebuild-agent1`) it redoes everything, because the team parser
(`model/data_prep.py`) still writes is_repeat with the exact-timestamp rule (4 lines on BGL). Manual: `python -m agents.log_analyst.complete_handoff [--force]`.

**Template masks (fixed 2026-12-07).** The first parse masked 0x-hex and plain numbers, but not register / crash dumps
(`lr:003625f0 cr:20000000`, `12:28244842 13:1eeeeeee`, `r08=…`, `summary……1`). Drain then made one template per register
combination: 935 templates, 553 of them numbers only. `config/dataset_configs.py` (BGL `extra_masks`) now also masks: 8-hex after `:`,
bare 8-hex words that contain a digit (`003a90fc`, not `deadbeef`), dotted padding `\.{3,}\S*`, and numbered register names before `=`.
`python -m agents.log_analyst.remine_templates` applied this to the existing hand-off without re-parsing the 743 MB raw log: Masker + Drain
on the 358,357 distinct messages (89,898 after masking) → **385 templates, 6 numbers-only** (the big one, `<*>:<*> <*>:<*> …`, 18.5k lines).
It rewrote logs.parquet template_id, templates.parquet/csv, windows_5m_rack (only unique_templates / new_templates change; checked that the
builder reproduces the old file exactly from the old ids) and windows_1m_global. A fresh parse with the new config should give the same grouping (same Masker, same Drain, messages in the same first-appearance order), but this was not re-run on the raw file.
Side effects of masking: 7 new templates merge variants of one message (e.g. `enable overflow / underflow … exceptions`, two `rts: bad message header`
reasons); 1 old template (`correctable errors exceeds threshold`) is now split in 2. Backup of the pre-fix files: session scratchpad `processed_before_remine/`.

### Agent 2: anomaly detector (`agents/anomaly_detector/`, version **a2-0.5**)
0. `template_filter.py`: from the TRAINING period only, learn the error templates that are harmless (≥ 20 error lines, < 5% labelled anomalous → 105 templates (121 before the Agent 1 template fix), saved in `data/outputs/harmless_templates.csv`). This is the only label use in Agent 2.
1. Fill the rack × 5-min grid (empty windows = 0). The UNKNOWN rack is left out.
2. Signals: **`susp_errors`** (error lines whose template is NOT harmless; floor 0.25, so 1 line on a quiet rack gives z = 4), `new_templates`, `rare_templates`. `error_ratio` is still computed but no longer raises alerts (a template seen fewer than 5 times *before this line*, rolling).
   `log_total` is used only by the load-spike gate.
3. Robust z-score for each rack: z = (x − median) / max(1.4826·MAD, floor), using the previous 288 windows (24 h), current window excluded.
   MAD floors: error_ratio 0.05, new/rare 1.0, log_total 0.25. Minimum counts: errors ≥ 3, new ≥ 2, rare ≥ 2.
4. Flag when max z ≥ z_hard (4.0). **serious** = susp_errors has z ≥ 4. **watch** = only rare/new templates jumped.
   Load-spike gate: volume z > 3 and all other signals < 2.5 → suppressed (logged in suppressed.json).
5. Merge flagged windows ≤ 10 min apart. alert_time = end of the first window. 60-min cooldown per rack.
6. Alert budget: raise z_hard in steps of 0.5 until there are ≤ 6 alert moments/day on *training*. Training gives 3.09/day, so z_hard stays 4.
Output: `data/outputs/anomalies.json`. Each record has rack, level, window, signal, observed vs baseline, z, top_templates,
evidence_log_ids and blast_radius. Also scorecard.json, detection_decisions.json, scores.parquet.

### Agent 3: correlator (`agents/correlator/`, version **a3-0.1**). Reads no labels.
1. Takes **every flagged window** from `scores.parquet` (12,229 after the Agent 1 template fix; 12,233 before), including those Agent 2's cooldown kept quiet. Alerts (7,995; 7,997 before) are used only for evidence.
2. Groups them with union-find: any rack within `gap_min` = **60 min** of the incident's last window end, or the same rack again within 60 min (= Agent 2's cooldown).
   The gap was chosen on TRAINING by `evaluation/evaluate_incidents.py` (lowest merged + split).
3. Suspicious lines (error lines not on Agent 2's harmless list) inside those windows → **threads** (one per template, top 5).
4. **Origin** = earliest suspicious line. If other racks start within 1 s → `simultaneous`, with `rack = None` (never invented).
5. Context, only what BGL has: racks, midplanes, node types (io_node / compute_node / link_card / service_card / node_card), components,
   kind = application/job (≥ 50% APP lines) or system/hardware. Spread: racks in the first window, peak, minutes until the last rack joined, timeline with racks_so_far.
Output: `incidents.json` (full records + evidence log IDs + anomaly IDs), `incidents.parquet` (flat, for Agent 4 / dashboard), `correlation_decisions.json`.

### Agent 4: risk (`agents/risk/`, version **a4-0.2**). Reads no labels. Transparent, not ML.
Decides at the **end of each incident's first 5-min window** (`decided_at`), using only what is known then.
- **Impact now (certain):** racks flagged in the first window → single (1) / multi (2–7) / wide (≥ 8).
- **Escalation hints (measured):** `simultaneous_now` = several racks' first suspicious line within 1 s (shared cause);
  `same_rack_recent` = a rack here had an incident that **ended** in the last 6 h (recurring problem).
- **Risk matrix** (chosen on TRAINING incidents): no hint → Low / Low / Med; ≥ 1 hint → Med / Med / High (for single / multi / wide).
- **Route:** High → investigate, Med → recommend, Low → note (`state["routes"]` in the graph, for Agent 5 / the Investigator).
- **Target used to learn and grade the table** (never an input): *escalated* = the finished incident lasted ≥ 30 min OR reached racks
  not in its first window. It agrees 90% with "a labelled failure still starts after the first window" (121 of 135 escalations).
- `risk_table.json` = escalation rates per cell / band / hint on the 346 training incidents; every record's `reasons` quotes them,
  e.g. "several racks failed in the same second (training: 37% escalated vs 23% without)".
- Outputs: risk.json (per incident: risk, route, impact, racks_now, escalation_chance, hints, reasons, context), risk.parquet,
  risk_table.json, risk_decisions.json. Features (`features.py`) also compute history/template features kept for the Advisor.
- **Live status (a4-0.2):** at every new flagged window the IMPACT is updated from racks hit so far and the risk follows the same matrix
  (`live` list: time, racks, impact, risk, reason; `risk_now`, `upgraded_at`; `route` follows `risk_now`). Hints stay as decided at the start.
  This is a fact about blast radius, **not a forecast**. Predictive live hints were tested and rejected: "spreading" + "still active after
  2–3 windows" won on training (step AUC 0.63 vs 0.53) but LOST on dev-test (0.59 vs 0.63), so they don't transfer.
- **Type → owner (a4-0.2), a labelled POLICY:** first-window APP share ≥ 50% → application/job → "job owner / scheduler"; otherwise
  system/hardware → "system administrators"; no suspicious line → unknown → "operator triage". Type never changes the risk: it does not
  predict escalation (training job 34% vs hardware 46%; dev-test 43% vs 28%, i.e. it flips).
- **Why not ML:** on the same incidents, logistic regression reached dev-test AUC 0.56 (training CV 0.70), GBM 0.51, and a model
  re-scored at every window 0.57. The two hints were the only signals that held from training to dev-test.

### Agent 5: recommender + evidence checker (`agents/recommender/`, version **a5-0.1**). Reads no labels.
One recommendation for **every** incident (priority from Agent 4's `risk_now`: P1 High / P2 Med / P3 Low = later, never hidden).
- **Playbook** (`playbook.py`): 10 cause categories written from what the BG/L messages MEAN (power/thermal, interconnect, memory/CPU,
  Lustre file system, control network, Ethernet, job launch/config, compute↔I/O-node comm, job runtime abort, kernel crash) +
  crash-dump context + unknown + "no suspicious threads". Each has owner, meaning, likely cause, urgency and action templates.
  Regexes on Agent 1 template text, first match wins (interconnect before memory/CPU: "external input interrupt … torus error" is a link fault).
  Coverage: 2 of 887 threads (all 488 incidents) stay unknown; one real message per BGL alert tag lands in the right category for all 41 tags.
- **Main category:** the earliest cause thread (crash dumps / unknown never main while a cause exists). "Earliest" beat "most lines"
  on TRAINING (77% vs 71% agreement). **Hardware-before-symptom rule** (chosen on TRAINING): if a memory/CPU line (e.g. `machine check <*>`,
  which Agent 2 treats as harmless because 98% of those lines are routine) comes on the incident's racks before the first job-abort /
  I/O-comm / kernel-crash line, memory/CPU becomes the main category and the symptom goes to "also seen". Training 77% → 98%.
  Adding interconnect to the rule turned 25 correct job aborts wrong on training, so memory/CPU only.
- **Claims:** every fact is a claim with a log id: thread claims (Agent 3's template, lines, racks, first line), a spread claim
  (main-category lines and distinct nodes, counted in logs.parquet), top-3 node claims, the precursor claim. Actions are rendered only from
  the incident record and the claims; `why_this_category` explains the choice.
- **Evidence checker** (`check.py`, independent re-read of logs.parquet): each cited line exists, is on the incident's racks and inside its
  time; thread claims match Agent 3's record and the line's template; node/spread counts are RECOUNTED; the precursor really comes before
  the symptom's first line; the text names no log id, rack or hardware location that no claim backs.
- **Loop (graph):** recommender → checker → (problems) → recommender. Round 1 rebuilds the failing recommendations from the source;
  round 2 drops claims that still fail (a dropped precursor reverts the category to the symptom); then the final check sets `verified`.
  On the real data the first check finds 0 problems (488/488 verified, 2,336 cited lines): the loop is a guard for bugs and for the
  coming LLM Advisor's free text, and the tests plant errors to prove it works.
- Outputs: recommendations.json, recommendation_decisions.json, evidence_check.json.

### Advisor tools (`agents/advisor/tools.py`), built before the LLM (no API key on this machine yet)
Nine tools an LLM (or a person: `python -m agents.advisor.tools <name> '<json>'`) can call; `TOOLS` = JSON schemas in the
Anthropic/OpenAI tool format, `call(ctx, name, args)` = dispatcher that returns `{"error": ...}` instead of raising (bad name / args / id).
| Tool | Answers |
|---|---|
| list_incidents | filter by risk / category / rack / time / active_at; High first, Low kept |
| get_incident | facts, threads, risk with reasons and live updates, the recommendation |
| get_evidence | the cited log lines and what each was cited as |
| search_logs / top_templates | raw lines (24 h cap) / most frequent message types (7 days cap), no labels |
| similar_incidents | earlier incidents (ENDED before this one) with the same category; how many grew (label-free outcome) |
| rack_history | incidents on a rack that ended in the N days before a time |
| get_metrics | published dev-test numbers + the "ranks, doesn't forecast" caveat |
| check_answer | verifies every log id / rack / node name in a piece of text against the logs and the incident (guard for LLM answers) |
- **Replay-safe:** `Context(as_of=T)`: incidents appear once decided; risk, racks (from Agent 2 windows that had ENDED by T) and
  duration are as of T; threads of active incidents lose their final counts; evidence and log searches stop at T; similar/history are
  clipped to T. So the Advisor can run inside the dashboard's replay without seeing the future.
- Outputs bounded (≤ 50 rows, text cut at 300 chars). No label column is ever read.
- **Advisor chat** (`agents/advisor/chat.py`): an OpenAI-compatible tool-calling loop, default provider **Groq** (`GROQ_API_KEY`,
  model `LOGPULSE_LLM_MODEL`, default `openai/gpt-oss-120b`; `llama-3.3-70b-versatile` is not offered on this account). Model → tools → … → final text →
  **check**: every number must be in a tool result, every incident id it names must exist (and be decided by the replay clock),
  and `check_answer` on its log ids / racks / nodes (scoped to the incident if it names
  exactly one). Failed checks go back to the model (max 2 fixes); if still failing, the answer is returned with `verified = False`
  and the problems, never hidden. Max 8 model turns; tool results cut at 8,000 chars; tool errors and bad JSON go back to the model.
  CLI: `python -m agents.advisor.chat [--as-of T] "question"`; dashboard tab "Ask the Advisor" (uses the replay clock).
  The key is read from the environment only (Windows: also the User environment in the registry, so no restart is needed for the CLI).
  Never write the key into a file: git on this machine tracks the whole home folder.
  **Live test (2026-12-08, `openai/gpt-oss-120b`, Groq):** "Why is INC-0384 High risk?", a replay question at 13:35/13:36 and
  "most incidents per rack in December" → all verified (0–1 fix rounds); in replay it said Med on 5 racks and nothing about
  the later spread to 64 racks; for the December question it said the tools can't count per rack instead of guessing.
  Answers take ~35–75 s (reasoning model + fix rounds). The live test found 3 problems, all fixed with tests:
  (1) an invented "≈35 % escalation probability" passed the id check → new **number check**: every number ≥ 10 or with % must
  appear in a tool result or the question (fractions back percentages: 0.37 → 37%); ids, rack/node names, dates, times, template
  ids and IPs are not counted as numbers. (2) the model writes ids with Unicode non-breaking hyphens (INC‑0384), which hid them
  from the id patterns → hyphens are normalised before checking (and in the answer shown). (3) **a replay leak**: get_incident and
  the dashboard detail header showed the recommendation's saved priority, which comes from the FINAL risk (P1 for INC-0384 at
  13:35 while it was Med) → priority now follows the risk as of the clock.
  The checks back ids and numbers, not every sentence: a wrong reason built from real ids can still pass (seen once: "same rack
  recent" attributed to R77 without a tool saying which rack). The answer shows the tool calls so an operator can verify.

### Dashboard (`dashboard/app.py` Streamlit + `dashboard/data.py` testable data layer)
`python -m streamlit run dashboard/app.py` (or the `logpulse-dashboard` entry in `.claude/launch.json`), port 8501.
- **Incident queue:** ALL incidents (Low is never hidden), sorted active → High → Med → Low → newest; risk shown as a coloured badge
  *with the word*. Click a row (or pick it) for the detail: Agent 5 actions, meaning, cause, why this category, also seen, evidence-check
  status; Agent 4 reasons and live upgrades; racks-so-far chart; Agent 3 threads; the cited log lines (read from logs.parquet).
- **Replay ("as of" clock, +5 min / +1 h / +1 day):** only incidents decided by then, risk = last live entry at or before the clock,
  racks/duration so far, active vs ended. Default demo moment 2005-11-18 13:35: INC-0384 is Med, +5 min → High (64 racks).
  The recommendation text was written from the incident's lines up to its end; the UI says so for active incidents.
- **System activity:** error lines per hour; incidents per week by final risk; period boundaries (dev-test starts, hold-out).
- **Scorecards:** dev-test headline numbers (strict detection, alerts right vs random, incidents/day, Agent 4 AUC, Agent 5 category
  agreement vs majority guess), Agent 4 bands, Agent 5 table, the full end-to-end scorecard. **Pipeline:** the graph and the last run trace.
- No labels in operator views (activity uses total/errors only; evidence lines drop label columns). Hold-out incidents are shown
  (agents process them; only scoring is sealed).

### Predictor candidate (teammate's `model/predictor.py`, run with `evaluation/run_predictor.py`)
A supervised `HistGradientBoostingClassifier` that predicts P(a failure starts on this rack in the next 60 min) from 21 past-only features.
It uses monotonic constraints, a fit → validation → test split with one-horizon gaps, and a threshold chosen on validation (≤ 3 false alarms/day).

## Periods and the SEALED hold-out (`evaluation/periods.py`, set 2026-12-07)
| Period | From → to | Use |
|---|---|---|
| train | 2005-06-03 → 2005-11-01 06:00 (70% of span) | learning: harmless list, Agent 4 training |
| **dev-test** | 2005-11-01 06:00 → **2005-12-21 00:00** (49.8 days, 158 strict failure moments) | all scoring, tuning, comparisons |
| **hold-out (OPENED ONCE 2026-12-08)** | 2005-12-21 00:00 → 2006-01-04 16:00 (~14.7 days, 22 strict failure moments) | scored **once** at the very end |
- Every dev script stops at the hold-out through `split_time()` / `dev_end()`. Agents still *process* the hold-out (they read no labels).
- Only `python -m evaluation.score_holdout --final "reason"` scores it. Each opening is logged to `data/outputs/holdout_log.json`; a second needs `--again` and must be reported.
- Why ~15 days, not 10: the last 10 days held only 18 failure moments (one miss = 5.5 points of recall).
- **Honest caveat:** Agents 2 and 3 were scored on the full test period before the hold-out existed, so for them it is not fresh.
  It is fresh for Agent 4 onwards and for any later change to Agents 1–3. **Rule: never tune anything on hold-out numbers.**
- `tests/test_holdout.py` checks: only periods.py / score_holdout.py name HOLDOUT_START, saved scorecards end at it, the scorer refuses a 2nd opening.

## Metrics (`evaluation/strict_score.py` = slides, `evaluate.py` = loose, `early_warnings.py` = examples)
**Strict rules (the PDF report's, used on slides):** an alert counts only on the *failing rack*, from 60 min before the
failure starts until it ends (+5 min, because alerts fire at the end of a window). Failures starting within 10 min of each other = one
failure moment (180 in test).
- Detected = the moment got an alert on a failing rack before or during it · Warned early = before it started
- Alerts right = the alert's rack had a failure start within 60 min after the alert, or was failing at the time
- Baseline = the same alerts moved to random times (20 runs). Lift = Agent 2 / random.

**Loose rules (`evaluate_moments` in scorecard.json):** any rack, up to 120 min before and 60 min after the start,
30-min moments. Use these only for internal comparisons, never on slides.

## FINAL hold-out results (opened once, 2026-12-08 05:03 UTC, commit c8885f8, a2-0.5 / a3-0.1 / a4-0.2 / a5-0.1)
**The hold-out is now spent. Any further change must be reported as "after the hold-out"; a second opening needs `--again` and must be stated.**
Before opening, the scorer gained the end-to-end funnel and Agent 4/5 versions (dev-test pipeline scorecard checked identical after the refactor).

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

## Current results (BGL, a2-0.5)
**Dev-test period (2005-11-01 → 2005-12-21, hold-out excluded). These are the numbers to quote from now on:**
| | Value |
|---|---|
| Window P / R / F1 | **0.921 / 0.982 / 0.950** (3,305 anomalous of 916,992 windows; random precision 0.131) |
| Strict: alert moments/day, detected, early, alerts right, median warning | 3.16, **96.8%**, 8.9%, **91.6%** (random 3.6%), 45.8 min |
| Agent 3 (gap 60 chosen on training) | 121 incidents, compression 20.6, purity 0.942, coverage 0.968, merged 0.223, split 0.0 |
| a2-0.4 → a2-0.5 window F1 (50/60/70/80% splits) | 0.614→0.946, 0.645→0.956, 0.722→0.951, 0.774→0.969; bootstrap gain +0.232 [0.126, 0.359], 100% of resamples |

The tables below are the **full test period** (to 2006-01-04, before the hold-out was set), kept for history:
**Main view: anomaly detection per window** (a rack × 5-min window is anomalous if it holds ≥ 1 label line; 3,625 of 1,187,392):
| Method | Precision | Recall | F1 |
|---|---|---|---|
| **Agent 2 a2-0.5** | **0.927** | **0.983** | **0.954** |
| Agent 2 a2-0.4 (errors ≥ 3, level-based) | 0.641 | 0.855 | 0.733 |
| Any error line | 0.666 | 1.000 | 0.800 |
| Random, same number of windows | 0.133 | | |

**Incident view, strict rules** (`strict_score.py`):
| | Alert moments/day | Detected | Warned early | Alerts right | Median warning |
|---|---|---|---|---|---|
| **Agent 2 a2-0.5** | 2.8 | **97%** | 8% | **93%** | 46 min |
| Agent 2 a2-0.4 | 3.6 | 85% | 12% | 69% | 43 min |
| Random times | 2.8 | 5% | 4% | 3% | 31 min |
- Alerts right is 29× random. False alarms dropped from 0.88/day to 0.12/day (loose rules). Agent 2 now beats the naive error count (moment precision 0.955 vs 0.758).
- Trade-off: warned early fell from 12% to 8%. Fewer noisy alerts means fewer lucky early hits. Prediction belongs to Agent 4.

**Proof that a2-0.5 > a2-0.4** (`python -m evaluation.compare_versions` → `data/outputs/compare_versions.json`, window F1):
| Train on first | 50% | 60% | 70% | 80% |
|---|---|---|---|---|
| a2-0.4 | 0.626 | 0.658 | 0.733 | 0.785 |
| a2-0.5 | **0.948** | **0.959** | **0.955** | **0.972** |
- Bootstrap over 57 test days (70% split): F1 gain +0.224, 95% CI [+0.118, +0.360]. a2-0.5 wins in 100% of 1,000 resamples.
- Sensitivity on a validation slice inside training: F1 stays 0.917–0.987 across min_count 5–100 × share 1–20% (a2-0.4: 0.43). Our 20 / 5% gives 0.974. 1% would give 0.987 on validation (an optional change, chosen without the test set).
- Remaining errors (70% split): 99.6% of false-alarm lines come from error types **never seen in training** (e.g. "Temperature Over Limit on link card", "Link PGOOD error"). Flagging them is the right default for a detector, and several look like real problems the labels miss. All 61 misses are template "ciod: LOGIN … failed", which was harmless in training but labelled anomalous in test (label drift).

**Agent 3 incidents** (`evaluate_incidents.py`; an incident matches a failure moment starting from 60 min before it until its end):
| Test period | Incidents | Alerts per incident | Purity | Coverage | Merged | Split |
|---|---|---|---|---|---|---|
| **Agent 3 (gap 60, chosen on training)** | 142 | **19.6** | **94.4%** | **97.2%** | 20.4% | **0%** |
| No correlation (each alert alone) | 2,790 | 1 | 93.2% | 93.9% | 10.6% | 61.7% |
- Whole period: 488 incidents; 51% multi-rack, 111 of those start simultaneously; 356 system/hardware, 123 application/job.
- "Merged" stays around 20% for every gap from 5 to 60 min: real failure moments less than an hour apart both fall in one incident's 60-min early window. That comes from label granularity, not from over-grouping.

**End-to-end, the whole pipeline as one product** (`python -m evaluation.evaluate_pipeline [--replay]` → `pipeline_scorecard.json/.md`; dev-test, 158 strict failure moments):
| Funnel step | Share of real failures |
|---|---|
| Agent 2 alerted on a failing rack | 96.8% |
| Inside an Agent 3 incident | 96.8% (0% lost between Agents 2 and 3) |
| Incident rated Med or High | 48.7% |
| Incident rated High | 27.8% |
| Med or High by the incident's end (a4-0.2 live upgrades) | 58.9% |

| Operator workload per day | |
|---|---|
| Log lines → error lines → suspicious error lines | 20,415 → 1,835 → 1,027 |
| Agent 2 rack alerts → alert moments | 50.2 → 3.16 |
| **Agent 3 incidents → High / Med / Low** | **2.43 → 0.66 / 0.56 / 1.21** |

| What each stage adds | Items/day | Failures covered | Items on a real failure |
|---|---|---|---|
| No pipeline: rack-windows with an error line | 102.5 | 100% | 64.8% |
| Agent 2: rack alerts | 50.2 | 96.8% | 91.6% |
| + Agent 3: incidents | **2.43** | **96.8%** | **94.2%** |
| + Agent 4: High + Med only | 1.23 | 48.7% | 93.4% |
| + Agent 4: High only | 0.66 | 27.8% | 93.9% |
- **Time to notice:** first alert on a failing rack median 2.4 min after the failure starts (slowest 10%: 4.6 min; 9% before it starts).
  Risk decision median 2.0 min (26% before it starts: the incident often opens on another rack first).
- **Key insight:** Agent 4 bands do NOT separate real from noise (93–94% of incidents in every band touch a real failure); they rank
  escalation. So Low means "handle after High/Med", never "hide": High alone covers only 28% of failures. The dashboard shows all incidents,
  sorted by risk.
- **Live replay** (`--replay`, cut 2005-12-01, training split frozen as in live use): Agents 2–4 rerun on data before the cut give
  **0 flag mismatches in 3,317,888 rack-windows, 425/425 identical incidents (ended ≥ 70 min before the cut), 425/425 identical risk + hints + live upgrades** (rerun with a4-0.2).
  The pipeline gives the same answers live as with hindsight.

**Agent 4 risk, dev-test** (`python -m evaluation.evaluate_risk` → `risk_scorecard.json`; 121 incidents, base escalation 36%):
| Band | Incidents | Escalated | More labelled failures after 1st window | Median racks |
|---|---|---|---|---|
| Low | 60 | 28% | 27% | 1 |
| Med | 28 | 36% | 32% | 3 |
| High | 33 | **52%** | 39% | 64 |
- Ordered on dev-test (and training: 16% / 35% / 42%). Ordinal AUC **0.61** (ML models 0.51–0.57; random bands, 95th percentile 0.58).
- High − Low = +23 points, 95% CI [+3, +45]: real but wide. 61% of escalations were flagged Med or High at the first decision.
- **Live (a4-0.2), dev-test:** 9 incidents upgraded, median 20 min after start, all 9 escalated (by construction: the upgrade follows growth).
  Escalations at Med/High: **61% at the first decision → 77% by the incident's end**. Step-level ranking of "more to come" unchanged
  (static 0.625, live 0.614). By type: job 39% vs hardware 35% escalation (not predictive).
- Hints alone rank better on dev-test (AUC 0.64) than the matrix (impact adds little to likelihood). Not switched: risk is meant to
  include blast radius, and switching after seeing dev-test would be tuning on it.
- Honest framing for slides: "Agent 4 ranks incidents by risk with a transparent, measured table; BGL gives weak early signals
  (best AUC 0.61), so risk is a triage aid, not a forecast." The hold-out has only ~21 incidents: its Agent 4 numbers will be noisy.

**Agent 5 recommendations** (`python -m evaluation.evaluate_recommendations` → `recommendation_scorecard.json`; graded against BGL alert tags,
mapped by hand to playbook categories from the tag meanings, all 41 tags; label lines on the incident's racks during it):
| | Training (346 inc., 331 with labels) | **Dev-test (121, 114 with labels)** |
|---|---|---|
| Known cause category (coverage) | 98.0% | **92.6%** |
| Main category = first labelled failure | 98.2% [96.7, 99.4] | **92.1% [86.8, 96.5]** |
| … without the hardware-before-symptom rule | 77.3% | 70.2% |
| … "most lines" rule instead of earliest | 70.7% | 60.5% |
| Baseline: always the training majority (memory/CPU) | 44.7% | 36.0% |
| Main category = majority of labelled lines | 85.8% | 71.1% (78.9% without the rule) |
| Main category among the labelled categories | 98.8% | 93.0% |
| Labelled categories the recommendation names (main + also seen) | 97.3% | 81.7% |
- Dev-test misses (9): 6 incidents whose threads are crash-dump lines only, labelled memory/CPU (machine check); 1 crash-dump → control
  network; 1 memory/CPU → job abort; 1 I/O comm → file system. Seen on dev-test, so **not fixed** (would be tuning on it).
- Honest caveat: agreement with the labels is about the CATEGORY. Whether the actions are right cannot be graded from BGL (no fix
  records); they come from what the messages mean. The labellers tagged the machine check before a crash, which is what the rule follows.

**Loose rules, GBM comparison (made with a2-0.4, same 233 alerts):**
| | Precision | Recall | Early | False alarms/day |
|---|---|---|---|---|
| Agent 2 a2-0.4 | 0.755 | 0.935 | 0.405 | 0.88 |
| GBM predictor (fixed) | 0.657 | 0.806 | 0.376 | 1.24 |
| Naive 15-min error count | 0.767 | 1.000 | 0.430 | 0.93 |
GBM row level: ROC AUC **0.52** (coin flip) for "failure starts within 60 min".

### What "training" means here
Agent 2 is **not an ML model**. Training = learning the harmless-template list (semi-supervised, from training labels) and choosing z_hard, floors and cooldown on the training period only (alert budget loop,
MAD-floor check of 0.48% windows with z ≥ 4, aim 0.1–1%). Supervised and unsupervised ML were tried and gave no gain:
ECOD (PyOD), PCA (loglizer), GBM. Keep the GBM as the Day-2 predictor and retest it on data that has real precursors (OpenStack / simulator).

## Data facts (from EDA, `notebooks/BGL_Data_Analysis.ipynb`)
- 4.75 M lines, 214 days, 64 racks + UNKNOWN (116,659 lines), 385 templates (935 before the dump masks), 7.34% alert lines, 0 parse failures.
- FATAL ≠ failure: 59.3% of FATAL lines are not labelled alerts. So level alone is a poor signal.
- 27.8% of lines are repeats. Alert lines repeat 52% of the time, normal lines 26%.
- 99.5% of rack-windows have 0 errors. Failures cluster: one system-wide event hits up to 64 racks.
- Episode gap sweep (per rack): 10/30/60 min → 9,918 / 8,229 / 7,267 episodes. We chose 30 min.
- Volume and error ratio correlate at 0.40, so use the error *ratio* and not raw counts, and gate load spikes.
- BGL "precursors" are mostly crash dumps during the failure. Real lead time is short, so don't sell lead time.
- No CPU, memory or latency fields: those scenarios need OpenStack or a simulator.

## Decision log
| Date | Decision | Why |
|---|---|---|
| 2026-12-07 | BGL is the main dataset. OpenStack and GAIA/simulator are stretches | BGL has line labels, size and a time span; the others add metric scenarios |
| 2026-12-07 | Rack = service; 5-min windows; 24-h robust baseline | racks are the natural failure unit; median/MAD resist storms |
| 2026-12-07 | Error ratio instead of raw error count | volume and errors correlate (0.40); fewer load-driven false alarms |
| 2026-12-07 | Evaluate per failure moment, plus a time-shifted random baseline | one storm on 64 racks must not count 64 times; lift is more honest than accuracy |
| 2026-12-07 | Cap the match window at start +60 min (not the episode end) | some episodes last days and would make any alert look right |
| 2026-12-07 | a2-0.4: rolling past-only rarity (was a frozen training snapshot) | drift: rare/window was 0.000 in train vs 0.358 in test, giving 10.2 alerts/day; now 0.001 vs 0.001 and 3.6/day |
| 2026-12-07 | Watch tier effectively gone in a2-0.4 | old watch alerts were right 6% of the time; alerts right rose from 35% to 69%; early warning fell from 25% to 12% |
| 2026-12-07 | Agent 1 hand-off repaired: is_repeat recomputed, templates / 1-min windows / profile added | is_repeat was 4 lines (exact-timestamp rule); store.py needed templates.template |
| 2026-12-07 | GBM predictor: rolling rarity + label-free prediction rows | frozen rarity drifted; `elig` hid rows where a failure was in progress (label leak) |
| 2026-12-07 | Agent 2 stays the detector; GBM is not used on BGL | GBM AUC 0.52, precision 0.657 vs 0.755 |
| 2026-12-07 | Agent 3: group flagged windows (not alerts); same-rack link 60 min; gap 60 min chosen on training; tied origins → "simultaneous" | cooldown hid 35% of windows; 90% of multi-rack origins tie at window level; never invent a root rack |
| 2026-12-07 | Slides use the strict (report) rules only | the loose rules credit alerts on other racks |
| 2026-12-07 | Agent 2 is anomaly detection: main metric = window-level P/R/F1 against label lines | the standard BGL benchmark; the early-warning limits belong to Agent 4 |
| 2026-12-07 | **a2-0.5**: signal = suspicious errors (error lines minus 121 templates harmless in training) | level-based errors caused 1,733 false alarms, and the ≥ 3 gate caused 498 misses; F1 rose from 0.733 to 0.954 (the EDA notebook's "templates, not severity" advice) |
| 2026-12-08 | **Hold-out opened once** (all agents frozen, commit c8885f8) | final honest numbers: detection/grouping/categories held (F1 1.0 on an easier period, Agent 5 95%), Agent 4 weak (AUC 0.56, 21 incidents); reported as is |
| 2026-12-08 | Advisor model = openai/gpt-oss-120b; numbers must come from tools; replay priority follows the risk as of the clock | live test: llama-3.3-70b is not on the account; the model invented a probability that passed the id check; the saved priority leaked the final risk into replay |
| 2026-12-08 | Advisor LLM = Groq (OpenAI-compatible) with a check-and-fix loop | the key provided is a Groq key; answers must pass the same evidence rules as Agent 5, failures are shown not hidden |
| 2026-12-08 | Advisor tools first (LLM-agnostic, replay-safe, with an answer checker); LLM later | no API key on this machine; the tools are the part that can leak labels or the future, so they are built and tested first |
| 2026-12-08 | Dashboard: show every incident sorted by risk, replay clock instead of a generated live stream | "Low = later, never hidden" (Agent 4 finding); replay of the real BGL timeline is the live demo without generating data |
| 2026-12-08 | **Agent 5 a5-0.1**: playbook from message meanings + claims with log ids + independent evidence checker + repair loop in the graph | recommendations must be traceable; labels only grade the category (41 tags mapped by hand); dev-test 92% agreement with the first labelled failure vs 36% majority baseline |
| 2026-12-08 | Agent 5 main category = earliest cause, with hardware-before-symptom (memory/CPU only) | chosen on training: earliest 77% vs most-lines 71%; the rule → 98%; adding interconnect broke 25 job aborts. Dev-test 70% → 92% |
| 2026-12-08 | Stay on BGL, no generated or simulated data | the user's instruction; where BGL can't show something, say so |
| 2026-12-08 | End-to-end scorecard: funnel, time to notice, workload, ablation, live replay | stages were only graded alone; the product view shows 0% lost between agents, 20,415 lines/day → 2.43 incidents/day at 94% on a real failure, and identical live/hindsight results |
| 2026-12-08 | **a4-0.2**: live impact updates + type→owner policy; NO predictive live hints | spreading/still-active hints won on training but lost on dev-test; live impact is a fact (61% → 77% of escalations at Med/High by the end) and type flips between periods, so it routes but never scores |
| 2026-12-08 | Agent 4 Low = "later", never "hidden" | bands rank escalation, not realness (93–94% real in every band); High alone covers 28% of failures |
| 2026-12-07 | **Agent 4 = transparent likelihood × impact matrix**, not ML; decides at start + 5 min | ML reached dev-test AUC 0.51–0.57; two hints (simultaneous start, same rack recent) held on both periods; the matrix gives 28/36/52% escalation on dev-test, AUC 0.61, and every risk has a quotable reason |
| 2026-12-07 | Graph gets real branches: no anomalies → report, no incidents → report, risk routes High/Med/Low | quiet periods skip work; routes feed Agent 5 / the Investigator |
| 2026-12-07 | **Sealed hold-out** = last ~15 days (from 2005-12-21), set before Agent 4; all dev scoring stops there | a never-tuned period for the final, honest number; 15 not 10 days because 10 days had only 18 failure moments |
| 2026-12-07 | Agent 1: mask register dumps at the source, re-mine templates on distinct messages (no re-parse) | 553 of 935 templates were numbers-only splits of one dump format. After: 385 templates. Agent 2 window P/R/F1 0.927/0.983/0.954 and strict scorecard identical; 4-split comparison identical except 1 number (0.919 → 0.918); harmless list 121 → 105 templates, but its verdict changed on only 788 of ~988k error lines; Agent 3: 485 of 488 incidents identical (start + racks), test incident scores identical; DUMP threads 163 → 39, mean threads per incident 7.0 → 5.65. So the fix cleans the output and makes the templates meaningful for Agents 4/5 and the Advisor; it was not why any score was high or low |

## Teammate EDA notebook "LogPulse · BGL Data Analysis" (slice: 3,035,445 lines, 70.3 days)
Its decisions, and whether the implementation follows them:
| Notebook decision | Status in code |
|---|---|
| Build the parser on the 2k sample; detect on dense data with 5-min windows, rack = service | done |
| Severity is unreliable (60% of FATAL lines are normal), so baseline on **templates**, not levels | done in a2-0.5 (`susp_errors` = errors minus harmless templates) |
| Per-rack baselines, robust z with a floor, zero-fill empty windows | done, but zero-fill + floor turns z into a fixed threshold (see diagnosis 2) |
| Error ratio instead of counts, to suppress load spikes | done (the load-spike gate never fires on BGL) |
| Bundle repeated messages into single events to avoid alert fatigue | **not done**: `is_repeat` is flagged but no agent uses it |
| Feed high-lift precursor templates (60 min before failures, train only) into the detector | **not done**: rare/new signals are generic. Full-data check: 65% of failing racks are silent in the hour before |
Full-data numbers (4.75 M lines, 214 days) replace the slice numbers wherever they differ.

## Agent 2 is ANOMALY DETECTION (scored per window), not failure prediction
Ground truth: a rack × 5-min window is anomalous if it holds ≥ 1 BGL label line (the standard BGL benchmark). Test period: 3,625 anomalous of 1,187,392.
| Method (test) | Precision | Recall | F1 |
|---|---|---|---|
| Agent 2 a2-0.4 | 0.641 | 0.855 | 0.733 |
| Any error line (level-based) | 0.666 | 1.000 | 0.800 |
| Known-bad templates from training only | 0.998 | 0.176 | 0.300 |
| **Error lines minus 111 error templates that were harmless in training** (alert share < 5%, ≥ 20 lines) | **0.929** | **0.983** | **0.955** |
- Agent 2's misses: 498 of 526 are windows with only 1–2 anomaly lines (the `errors ≥ 3` minimum-count gate).
- Agent 2's false alarms (1,733) are FATAL/ERROR lines with no label: the level-based signal the EDA notebook warned about.
- The template filter learns from *training* labels (semi-supervised). That's allowed: it is fit on the train period only and never sees the test period. Say so on slides.
- The early-warning / prediction diagnosis below applies to Agent 4 (predictor), not to Agent 2.

## Root-cause diagnosis (2026-12-07): why early warning is weak (prediction, Agent 4)
Measured on the full data, test period. Scripts are in the session scratchpad (diag1–3), and their logic is described below.
1. **Circular target.** All 348,460 label lines are FATAL, so they are part of the `errors` Agent 2 counts. 64% of flagged
   windows contain label lines, and in 62% the errors *are* only label lines. "Detected 85%" mostly means the detector saw the label itself.
2. **Sparse event log treated as a dense time series.** A rack logs anything in only 2.3% of 5-min windows, and an error in 0.46%.
   The zero-filled 24-h baseline has median 0 and MAD 0 in 100% of serious alerts, so the MAD floor always applies. The "robust z" is
   exactly the fixed rule `errors ≥ 3 and error_ratio ≥ 0.2` (4,825 vs 4,832 windows). That is why it equals the naive error count.
3. **Little precursor signal in BGL.** In 65% of test rack-episodes, the failing rack logged nothing in the hour before. Only 3.6% had
   a non-label error. System-wide, a non-label error appears in the hour before 25.6% of failure moments vs 14.5% of random hours
   (1.8×). So the ceiling for early warning is low no matter which detector we use.
4. **The target mixes predictable and unpredictable failures.** APPSEV (3,580 of 8,229 episodes) are mostly job/user errors
   (e.g. "Error loading … invalid or missing program image"). 56% of episodes last < 1 min.
5. **Scoring contamination.** In 4.3% of test episodes, the previous episode's label lines fall inside the 60-min "early" window.

## Known issues / to do
- ~~Agent 1 template mining over-splits register dumps~~ fixed 2026-12-07 (935 → 385 templates, see Agent 1). Empty messages (34,470 lines) stay one template on purpose.
  Agent 3 still maps the 6 numbers-only templates to one DUMP thread.
- `model/detector.py` (teammate): uses raw error counts, uses a label-derived mask `grid.elig | grid.active`, and writes scoring fields into its output.
- `agents/anomaly_detector/evidence.py` puts suspicious error lines first, but still uses training-only "common" templates for rare ones (low priority).
- The harmless list is fixed at the split. Live, it should be relearned periodically from confirmed incidents.
- Early warning is weak (8.9% strict on dev-test) and so is escalation prediction (Agent 4 AUC 0.61). BGL gives little early signal; OpenStack / simulator scenarios could show more.
- Agent 5: 6 dev-test incidents with crash-dump threads only are labelled memory/CPU; seen on dev-test, so left unfixed.
- The PDF report `LogPulse_Agent2_Results.pdf` still shows a2-0.3 numbers (10.2/day, drift 0.358). Update it to the a2-0.5 tables above.
- The test period was looked at several times while building, so treat the results as slightly optimistic.

## Agent 3 (correlator) pre-build analysis (2026-12-07, a2-0.5 outputs)
- Input: 7,997 anomalies (all but 18 serious) on 64 racks. Grouping by time (single linkage) gives 642 / 612 / 560 incidents at a
  5 / 10 / 30-min gap: stable, and no mega-chains (longest 385 min, p99 30 min at 10 min). About 13× fewer items than raw alerts.
- 47% of incidents span > 1 rack, and the top 1% span all 64. 13% mix templates; the biggest mixed ones are one job's ciod messages (related).
- Origin: 90% of multi-rack incidents tie in the first 5-min window. 52% still tie within 1 s at line level → report "simultaneous"; never invent a root rack.
- **Cooldown hides activity:** 12,233 flagged windows vs 7,997 anomaly records. The timeline and spread must come from `scores.parquet` (flag), not anomalies.json.
- Evidence lines: 94% are on I/O nodes (`I:J18`), 87% component APP. Most incidents are job/application events seen by I/O nodes. BGL has no
  environment/version/dependency fields: enrich only with what exists (rack, midplane, node type, component, template category).
- vs labels (test, ±60 min): 95% of incidents overlap a real failure and 98% of failures are covered. But 29% of incidents overlap > 1 failure
  (merged) and 23% of failures are split over > 1 incident. Choose the gap on training only, and keep per-signature "threads" inside an incident.
- Evidence is a 5-line sample per anomaly: incident counts must come from logs (store.py), not from the evidence lists.

## Testing (whole suite 234 pass, 1 skipped)
**Advisor chat** (`tests/test_advisor_chat.py`, 11 tests, scripted fake model, no network): tool calls run and their results reach the
model; a bad answer (missing log id, foreign rack) is sent back with the problems and fixed; one that stays bad is returned flagged
(invented incident id); the replay clock reaches the system prompt and the tools, and naming a future incident fails the check; unknown
tool / bad JSON go back to the model; step limit; bounded tool output; key only from the environment. The tests caught a real bug:
the incident-id pattern only matched 4-digit ids, so invented ids like "INC-Z" escaped the check. Added after the live test: numbers
must come from tools (35% rejected, 0.37 → 37% and 2,336 accepted, ids/dates/IPs ignored, and the loop sends it back), and Unicode
hyphens can't hide an invented id. Replay priority: tools at 10:06 give Med's P2, at 10:12 High's P1; a dashboard test forbids the
saved (final) priority. Both fail when the fix is removed.
**Advisor tools** (`tests/test_advisor.py`, 15 tests, planted 3-incident world): schemas match function signatures (names, required),
dispatcher returns errors; filters/order/limit; similar and history are past-only (a later incident is never "similar"); evidence and
log search; replay at 10:04 / 10:06 / 10:12 (not decided → hidden; Med with 1 rack, no final counts, no future evidence or logs;
High with 2 racks after the upgrade); check_answer accepts backed text and catches 5 planted errors; no label in any output or in the code;
real-data smoke (no errors, bounded lists, Agent 5's own actions pass check_answer). Mutation check: 11/11 caught.
**Dashboard** (`tests/test_dashboard.py`, 7 tests): replay shows only what was known (not decided yet → hidden; Med with 5 racks at
+7 min; High with 64 racks after the upgrade; ended after the end), decision-time boundary to the second, hindsight uses final risk and keeps
Low, active sorted before ended, periods, no labels in operator views, real outputs. Mutation check: 5/5 caught (future live entries,
final rack count in replay, Low hidden, shown before decision, labels in evidence).
**Agent 5** (`tests/test_agent5.py`, 47 tests): 20 real BGL messages → the right category (incl. torus before memory, LOGIN chdir I/O error
vs No such file); main-category rules (dump/unknown never main, no threads); a planted mini world (machine check 10:02, rts panic 10:05,
lines on another rack and after the end): the hardware-first rule fires only when hardware comes first and can be switched off; counts
and nodes come only from the incident. The checker catches 11 planted errors (missing line, wrong rack, outside time, wrong thread count,
wrong node count, wrong node, uncited log id in text, foreign rack in text, unbacked hardware location, precursor after the symptom,
precursor not hardware). Loop: a corrupted hand-off is repaired in round 1; a bug that survives rebuilding is dropped in round 2 (3 checks,
last clean); a dropped precursor reverts to the symptom; graph routing (rounds 1–2 loop back, round 3 → report) and the graph nodes run.
No labels (static + flipped labels → identical output). Real data: every incident verified, priority = risk_now, no unfilled placeholder;
scorecard ≥ 85% on dev-test and ≥ majority baseline + 40 points, rule choice from training, hold-out untouched.
**End-to-end scorecard** (`tests/test_pipeline_scorecard.py`): hand-computed funnel (early alert, lost between agents, never detected, wrong rack),
alert-window boundaries (60 min before / end + 5 min, one second outside fails), and on real data: same failure count and detection as the strict
scorecard, hold-out sealed, funnel steps nested, replay has 0 flag mismatches.
**Agent 4** (`tests/test_agent4.py`, 40 tests): all 6 matrix cells + impact boundaries (1/2/7/8 racks); hand-computed rate table;
empty training table doesn't crash; planted incidents get the right hints (3 racks same second → simultaneous; a spread starting on 1 rack
→ racks_now 1; R2 again 100 min later → same rack recent). **No future data:** for every incident, cutting scores and logs at its
decision time gives identical decision features; making an incident last 10 h on 64 racks doesn't move its risk; an earlier incident still
running doesn't count as history. No labels (static check + flipped labels). Graph branches. Real data: every incident scored with ≥ 2
reasons, decided_at = start + 5 min, bands ordered on dev and training, rate table built from training incidents only.
a4-0.2: live upgrades follow racks so far (4 sequences incl. "already High, nothing logged"), the live list is a causal prefix (cutting the
timeline at any step gives exactly the entries decided by then, with the FINAL rack count left in on purpose), type rule boundaries
(APP 0.49 / 0.5 / no lines), type never changes risk (synthetic + every matrix cell), real data: risk_now ≥ risk, route = risk_now,
live list ordered and consistent with upgraded_at, owner matches type.
Mutation check: 7/7 caught (future windows in features, history counting running incidents, impact from final racks, hint threshold off
by one, rate table learned on all incidents, live impact from final racks, job type lowering risk). Two survived at first (rate table,
job type on small incidents) and led to the rate-table tests and the every-cell type test.
**Agent 1 templates:** `tests/test_extractor.py` pins the dump masks (GPR, lr/cr, iar/dear, dotted padding, `r08=`), checks real sentences and
a-f-only words (`deadbeef`, `decade`) are not masked, and that one dump format becomes one template. `tests/test_agent1_real.py` (real data):
≤ 450 templates, ≤ 10 numbers-only, every line's template_id is in templates.parquet.
**Agent 3 on real data** (`tests/test_agent3_real.py`, 12 tests): every flagged window and every alert in exactly one incident; ids ordered;
durations, racks, spread (never shrinks) and thread totals consistent; origin rules (simultaneous → rack None); kind matches components;
incidents sharing a rack never overlap in time; evidence lines exist on the incident's racks and inside its time; deterministic;
dropping 5% of windows moves the incident count ≤ 5%; no numbers-only threads.
**Human audit** (`python -m evaluation.audit_incidents` → `data/outputs/incident_audit.md`): 6 random test incidents + all 7 with no labelled failure nearby,
each with its raw lines. The audit found 2 bugs the tests had missed: (1) DuckDB printed raw times in local IST → now UTC;
(2) register-dump lines filled the threads as `<*> <*> <*> <*>` → grouped into one DUMP thread. Both now have regression tests.
The 7 no-failure incidents: link-card temperature over limit, ciod node-map file errors, 2 job-launch failures on all 64 racks
("-mode VN" / "not a CNK program image"), 2 watch-only (new/rare templates). These are real anomalies the labels don't mark, not grouping errors.
**Agent 3:** 5 planted incidents (two templates at once, a cooldown-hidden repeat, a separate repeat, a simultaneous 3-rack event, a 3-rack spread).
Grouping boundaries (exactly 60 min vs 61), no chaining across gaps, no label use (static check + flipped labels), and a hand-computed incident metric.
Mutation check: 5/5 caught (same-rack link removed, invented origin on ties, harmless lines kept, `<` instead of `<=`, unflagged windows used).

**Agent 2:**
A synthetic 4-day scenario plants 8 cases with known answers (see the file docstring). Levels:
- **Behaviour:** exactly 2 serious alerts on R2 (a never-seen error, then again after the cooldown). No alert for: a harmless-template storm,
  a 20× INFO load spike (logged as a spike), the 24-h warm-up, the UNKNOWN rack, unparsed lines. Evidence IDs exist, are on the alert's rack
  and inside its window, and include the suspicious line.
- **Leakage:** flipping every test-period label gives identical alerts. A static check that detect/evidence/config never mention labels.
  The harmless list ignores rows after the split. Baseline is causal, and the current window is excluded from its own baseline.
- **Boundaries:** harmless thresholds at exactly 20 lines / 19 lines / exactly 5% / 2.5%. A line at 4:59.999 vs 5:00. Quiet data → 0 alerts.
- **Metamorphic:** renaming racks only renames alerts. Adding harmless noise adds no alerts.
- **Metrics:** hand-computed TP/FP/FN, perfect and empty predictors, one failure on 64 racks counts once.
- **Real-data regression** (skipped if outputs are missing): window F1 ≥ 0.95, P ≥ 0.90, R ≥ 0.97, F1 ≥ old rule + 0.15. Evidence IDs from ~200 real anomalies are on the right rack.
- **Mutation check (manual, 2026-12-07):** 5 planted bugs (level-based errors, harmless list peeking at the test period, UNKNOWN not excluded,
  baseline including the current window, cooldown removed). All 5 are caught. M4 survived at first, which led to `test_baseline_excludes_current_window`.
- **Not covered yet:** performance/memory limits on the full data, malformed raw lines (Agent 1 parser fuzzing), DST/timezone-naive input,
  drift monitoring on live data, other datasets (OpenStack).

## Commands
```
python -m agents.log_analyst.complete_handoff        # repair/fill Agent 1 files
python graph.py --rebuild                            # Agent 1 → Agent 2, writes data/outputs/
python -m evaluation.strict_score                    # headline numbers (strict rules) -> scorecard_strict.json
python -m evaluation.early_warnings                  # early warnings with evidence
python -m evaluation.run_predictor                   # GBM predictor, scored like Agent 2
python -m agents.correlator.run                      # Agent 3 alone -> incidents.json / .parquet
python -m evaluation.evaluate_incidents              # incident scorecard + gap sweep (chosen on training)
python -m agents.log_analyst.remine_templates      # re-mine templates on the existing hand-off (no raw re-parse)
python -m pytest -q                                  # 234 pass, 1 skipped
python -m agents.advisor.tools [name '<json args>']   # list / call the Advisor tools
python -m agents.advisor.chat [--as-of T] "question"  # Advisor chat (needs GROQ_API_KEY)
python -m streamlit run dashboard/app.py              # operator dashboard (port 8501)
python -m agents.risk.run                           # Agent 4 alone -> risk.json / risk_table.json
python -m evaluation.evaluate_pipeline [--replay]   # END-TO-END scorecard -> pipeline_scorecard.json/.md (replay ~5 min)
python -m evaluation.evaluate_risk                   # Agent 4 dev-test scorecard -> risk_scorecard.json
python -m agents.recommender.run                     # Agent 5 + evidence checker loop -> recommendations.json, evidence_check.json
python -m evaluation.evaluate_recommendations        # Agent 5 graded vs BGL alert tags -> recommendation_scorecard.json
python -m evaluation.score_holdout --final "reason"   # SEALED: once, at the very end only (includes Agent 4)
python -m evaluation.audit_incidents                 # human audit sheet -> data/outputs/incident_audit.md
python -m evaluation.compare_versions                # proof a2-0.5 > a2-0.4 (4 splits, bootstrap, sensitivity)
```
