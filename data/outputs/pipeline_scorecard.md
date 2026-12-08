# LogPulse end-to-end scorecard (dev-test 2005-11-01 → 2005-12-21, hold-out sealed)

## 1. Failure funnel (158 real failure moments)
| Step | Share of failures |
|---|---|
| Agent 2 alerted on a failing rack | 96.8% |
| Inside an Agent 3 incident | 96.8% |
| Incident rated Med or High by Agent 4 | 48.7% |
| Incident rated High | 27.8% |
| Med or High by the incident's end (live upgrades) | 58.9% |
| Lost between Agent 2 and 3 | 0.0% |
| Never detected | 3.2% |

## 2. Time to notice (minutes from failure start; negative = before it)
| | Median | Slowest 10% | Before the failure started |
|---|---|---|---|
| First alert (Agent 2) | 2.4 | 4.6 | 9% |
| Risk decision (Agent 4) | 2.0 | 4.6 | 26% |

## 3. Operator workload per day (49.8 days)
| Stage | Per day |
|---|---|
| log lines | 20,415 |
| error lines | 1,835 |
| suspicious error lines | 1,027 |
| agent2 rack alerts | 50.21 |
| agent2 alert moments | 3.16 |
| agent3 incidents | 2.43 |
| agent4 high | 0.66 |
| agent4 med | 0.56 |
| agent4 low | 1.21 |

## 4. What each stage adds
| View | Items/day | Failures covered | Items on a real failure |
|---|---|---|---|
| no pipeline: every rack-window with an error line | 102.5 | 100.0% | 64.8% |
| Agent 2 only: rack alerts | 50.2 | 96.8% | 91.6% |
| + Agent 3: incidents | 2.43 | 96.8% | 94.2% |
| + Agent 4: High + Med only | 1.23 | 48.7% | 93.4% |
| + Agent 4: High only | 0.66 | 27.8% | 93.9% |

## 5. Live replay (Agents 2–4 rerun on data cut at 2005-12-01)
- 3,317,888 rack-windows compared: **0 flag mismatches**
- incidents that ended ≥ 70 min before the cut: full 425, cut 425, identical 425
- same risk, hints and live upgrades: 425/425
