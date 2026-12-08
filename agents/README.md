# Agents

Each agent reads the previous agent's files and writes its own to `data/outputs/` (Agent 1 writes to `data/processed/`).
`graph.py` wires them into one LangGraph `StateGraph`; each can also run alone. No agent reads labels.

| Agent | Folder | Run alone | Writes | In one line |
|---|---|---|---|---|
| 1 Log analyst | `log_analyst/` (+ `parsers/`, `processing/`) | `python -m agents.log_analyst.complete_handoff` | logs.parquet, templates, windows, profile | every line parsed, 385 templates, log ids `L-n` |
| 2 Anomaly detector | `anomaly_detector/` | `python graph.py --rebuild` | anomalies.json, scores.parquet | suspicious errors (minus training-harmless templates), robust z per rack |
| 3 Correlator | `correlator/` | `python -m agents.correlator.run` | incidents.json/.parquet | flagged windows → incidents with threads and origin |
| 4 Risk | `risk/` | `python -m agents.risk.run` | risk.json, risk_table.json | impact × escalation hints, with quoted reasons, live upgrades |
| 5 Recommender | `recommender/` | `python -m agents.recommender.run` | recommendations.json, evidence_check.json | playbook actions, every claim cited, independently checked |
| Advisor | `advisor/` | `python -m agents.advisor.tools` / `python -m agents.advisor.chat "q"` | — | 9 replay-safe tools + a checked LLM chat |

## Graph
```
agent1 ─(ok)─▶ agent2 ─(anomalies)─▶ agent3 ─(incidents)─▶ risk ─▶ recommender ─▶ checker ─(clean)─▶ report
  └─(error)─▶ report    └─(none)─▶ report     └─(none)─▶ report            ▲            │
                                                                            └─(problems, max 2 repairs)
```
The state's `trace` collects what every node did; `report` writes `data/outputs/run_summary.json`.
The last full run: 7,995 anomalies → 488 incidents → 488 recommendations, checker found 0 problems.

## Design rules
- **Past-only:** baselines, rarity, risk hints and history use only data before the moment of the decision (tested by cutting the data).
- **Evidence first:** alerts, incidents, risks and recommendations carry log ids; Agent 5 and the Advisor are checked against `logs.parquet`.
- **Transparent over clever:** Agent 4 is a table, not a model, because ML did not beat it on dev-test (0.51–0.57 vs 0.61 AUC).
- **Never invent:** simultaneous starts give no root rack; unknown categories stay "unknown".

Full details, numbers and the decision log: [../README.md](../README.md) and [../CLAUDE.md](../CLAUDE.md).
