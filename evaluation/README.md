# Evaluation: how every number is measured

This folder is the **only** place that reads BGL labels (plus Agent 2's training-only harmless-template list).
The agents never see them. Outputs go to `data/outputs/`.

## Periods (`periods.py`)
| Period | From → to | Use |
|---|---|---|
| train | 2005-06-03 → 2005-11-01 06:00 (first 70% of the span) | learning thresholds, tables, rules |
| dev-test | 2005-11-01 06:00 → 2005-12-21 00:00 (49.8 days, 158 failure moments) | all reported numbers |
| hold-out (sealed) | 2005-12-21 00:00 → 2006-01-04 16:00 (~14.7 days, 22 failure moments) | scored once, at the very end |

Every dev script stops at the hold-out through `dev_end()`. Only `score_holdout.py` may name the hold-out start (a test enforces it).
Openings are logged in `data/outputs/holdout_log.json`; a second opening needs `--again` and must be reported.

## Scoring rules
- **Window level (Agent 2, the standard BGL benchmark):** a rack × 5-min window is anomalous if it holds ≥ 1 label line. Precision / recall / F1.
- **Strict incident level (headline):** an alert counts only on the **failing rack**, from 60 min before the failure starts until it ends (+5 min).
  Failures starting within 10 min of each other are one *failure moment*.
  - Detected = the moment got an alert on a failing rack before or during it. Warned early = before it started.
  - Alerts right = the alert's rack had a failure start within 60 min after it, or was failing at the time.
  - Baseline = the same alerts moved to random times (20 runs).
- **Loose rules** (`evaluate.py`, any rack, −120/+60 min): internal comparisons only, never headline numbers.
- **Escalation** (Agent 4 target, never an input): the finished incident lasted ≥ 30 min or reached racks not in its first window.
- **Agent 5:** main category vs the category of the first labelled failure line on the incident's racks during it (41 BGL tags mapped by hand).

## Scripts
| Command | Output | Measures |
|---|---|---|
| `python -m evaluation.strict_score` | scorecard_strict.json | Agent 2 strict scores vs random times |
| `python -m evaluation.compare_versions` | compare_versions.json | a2-0.5 vs a2-0.4 on 4 splits, bootstrap, sensitivity |
| `python -m evaluation.evaluate_incidents` | incident_scorecard.json | Agent 3 purity / coverage / merged / split + gap sweep on training |
| `python -m evaluation.audit_incidents` | incident_audit.md | human audit sheet with raw lines |
| `python -m evaluation.evaluate_risk` | risk_scorecard.json | Agent 4 bands, AUC, bootstrap CI, ablations, live upgrades |
| `python -m evaluation.evaluate_recommendations` | recommendation_scorecard.json | Agent 5 category agreement and baselines |
| `python -m evaluation.evaluate_pipeline [--replay]` | pipeline_scorecard.json/.md | funnel, time to notice, workload, ablation, live replay |
| `python -m evaluation.early_warnings` | early_warnings.json/.md | early-warning examples with evidence |
| `python -m evaluation.run_predictor` | predictor/ | teammate's GBM, scored like Agent 2 |
| `python -m evaluation.score_holdout --final "reason"` | holdout scorecard | **sealed**: once only |

## Results (dev-test)
| | Value | Baseline |
|---|---|---|
| Agent 2 window P / R / F1 | 0.921 / 0.982 / 0.950 | random precision 0.131 |
| Strict detected / alerts right | 96.8% / 91.6% | random 6.2% / 3.6% |
| Strict warned early / median warning | 8.9% / 45.8 min | random 5.7% / 33.5 min |
| Agent 4 ordinal AUC (escalation) | 0.61 | ML 0.51–0.57, random bands 0.58 (95th pct) |
| Agent 4 escalation Low / Med / High | 28% / 36% / 52% | base 36% |
| Agent 5 category = first failure | 92.1% [86.8, 96.5] | majority 36.0% |
| Pipeline: incidents/day, share on a real failure | 2.43, 94.2% | 102.5 error windows/day, 64.8% |

## Hold-out (opened once, 2026-12-08)
`python -m evaluation.score_holdout --final ...` → `data/outputs/holdout_scorecard.json`; the opening is in `holdout_log.json`.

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

## Known limits
- The dev-test period was looked at while building: treat it as slightly optimistic. The hold-out is the clean number.
- Agents 2 and 3 were scored on the full test period before the hold-out existed, so for them the hold-out is not completely fresh.
- BGL gives little early signal (65% of failing racks are silent in the hour before), so early warning and escalation prediction stay weak.
- Agent 5 actions cannot be graded: BGL has no fix records. Only the cause category is graded.
