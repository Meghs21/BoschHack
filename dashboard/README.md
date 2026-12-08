# Dashboard

```bash
python -m streamlit run dashboard/app.py      # http://localhost:8501
```
Reads `data/outputs/` (incidents, risk, recommendations, scorecards) and, for evidence and activity, `data/processed/`.
`data.py` holds all the logic (tested in `tests/test_dashboard.py`); `app.py` only draws it.

## Tabs
| Tab | Shows |
|---|---|
| Incident queue | every incident (Low is never hidden), sorted active → High → Med → Low → newest; risk as colour **and** word. Click one for its actions, meaning, likely cause, why this category, Agent 4 reasons and live upgrades, racks-so-far chart, threads and the cited log lines |
| Ask the Advisor | questions answered by the LLM through the tools, marked verified or flagged, with the tool calls (needs `GROQ_API_KEY`) |
| System activity | error lines per hour, incidents per week by risk, period boundaries |
| Scorecards | dev-test headline numbers with their baselines, Agent 4 bands, Agent 5 table, the end-to-end scorecard |
| Pipeline | the agent graph and the last run's trace |

## Replay
The sidebar clock ("as of", with +5 min / +1 h / +1 day) replays the real BGL timeline: only incidents decided by then, risk as it was then,
racks and duration so far. The Advisor uses the same clock. Demo: **2005-11-18 13:35** shows INC-0384 as Med on 5 racks; +5 min it is High on 64 racks.
This is a replay of real data, not a generated live stream.

No label column is shown in operator views.
