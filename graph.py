"""LogPulse multi-agent graph (LangGraph): Agent 1 -> 2 -> 3 -> 4, with room for Agent 5 / Investigator.

    python graph.py                          # reuse cached results where possible
    python graph.py --rebuild                # re-run Agent 2 (detection + scorecard)
    python graph.py --raw-log data/raw/BGL.log --rebuild-agent1   # parse raw logs first

    start -> log_analyst -(ok)-> anomaly_detector -(anomalies)-> correlator -(incidents)-> risk -> recommender -> checker
          error -> report      no anomalies (all quiet) -> report    no incidents -> report
    checker -(problems and round < max)-> recommender (repair) -> checker ...;  checker -(clean or max rounds)-> report -> end
    Agent 4 routes every incident: High -> investigate, Med -> recommend, Low -> note (state["routes"]).
    Agent 5 writes a recommendation for EVERY incident (priority from risk_now; Low = later, never hidden);
    the checker verifies every cited log line and number against logs.parquet.
"""
from __future__ import annotations

import argparse
import json
import operator
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.anomaly_detector import run as anomaly_run
from agents.anomaly_detector.config import Config
from agents.correlator import run as correlator_run
from agents.log_analyst import node as log_analyst
from agents.recommender import run as rec_run
from agents.risk import run as risk_run


class LogPulseState(TypedDict, total=False):
    # inputs
    data_dir: str
    out_dir: str
    raw_log: Optional[str]
    max_lines: Optional[int]
    rebuild: bool              # Agent 2
    rebuild_agent1: bool
    config: Any                # Agent 2 Config
    # Agent 1
    agent1_status: str
    agent1_steps: list
    profile: dict
    # Agent 2
    anomalies: list
    suppressed: list
    detection_decisions: list
    scorecard: dict
    # Agent 3
    incidents: list
    correlation_decisions: list
    # Agent 4
    risks: list
    risk_decisions: list
    routes: dict               # route -> incident ids (investigate / recommend / note)
    # Agent 5
    rec_config: Any
    recommendations: list
    rec_problems: list         # evidence-check problems of the last round
    rec_round: int             # checks done so far
    rec_history: list
    rec_decisions: list
    # shared
    error: str
    trace: Annotated[list, operator.add]   # every node appends what it did


def log_analyst_node(state: LogPulseState) -> dict:
    out = log_analyst.run(state)
    return {**out, "trace": [f"agent1: {out.get('agent1_status')} | " + "; ".join(out.get("agent1_steps", []))]}


def anomaly_detector_node(state: LogPulseState) -> dict:
    out = anomaly_run.run(state)
    return {**out, "trace": [f"agent2: {len(out['anomalies'])} anomalies, "
                             f"{len(out['suppressed'])} suppressed load-spike windows"]}


def correlator_node(state: LogPulseState) -> dict:
    out = correlator_run.run(state)
    return {**out, "trace": [f"agent3: {len(out['incidents'])} incidents | " + out["correlation_decisions"][0]]}


def risk_node(state: LogPulseState) -> dict:
    out = risk_run.run(state)
    routes = {k: [r["incident_id"] for r in out["risks"] if r["route"] == k] for k in ("investigate", "recommend", "note")}
    return {**out, "routes": routes,
            "trace": [f"agent4: " + out["risk_decisions"][0] + " | routes " + ", ".join(f"{k} {len(v)}" for k, v in routes.items())]}


def recommender_node(state: LogPulseState) -> dict:
    """First visit: build every recommendation. Later visits (sent back by the checker): repair the failing ones."""
    rnd = state.get("rec_round") or 0
    if rnd == 0:
        recs = rec_run.build(state)
        return {"recommendations": recs, "rec_history": [], "trace": [f"agent5: {len(recs)} recommendations built"]}
    recs = rec_run.repair(state, state["recommendations"], state["rec_problems"], rnd)
    return {"recommendations": recs, "trace": [f"agent5: repair round {rnd} on {len({p['incident_id'] for p in state['rec_problems']})} incidents"]}


def checker_node(state: LogPulseState) -> dict:
    problems = rec_run.check_all(state, state["recommendations"])
    rnd = (state.get("rec_round") or 0) + 1
    history = list(state.get("rec_history") or []) + [{"round": rnd - 1, "problems": len(problems), "examples": problems[:20]}]
    out = {"rec_problems": problems, "rec_round": rnd, "rec_history": history,
           "trace": [f"checker: round {rnd - 1}, {len(problems)} problems"]}
    if after_checker({**state, **out}) == "report":
        recs = rec_run.finish(state["recommendations"], problems, rnd)
        out |= {"recommendations": recs, "rec_decisions": rec_run.write(Path(state.get("out_dir", "data/outputs")), recs, history)}
    return out


def report_node(state: LogPulseState) -> dict:
    out = Path(state.get("out_dir", "data/outputs"))
    out.mkdir(parents=True, exist_ok=True)
    summary = {k: state.get(k) for k in ("agent1_status", "error", "profile", "detection_decisions",
                                         "correlation_decisions", "risk_decisions", "rec_decisions", "trace")}
    summary["routes"] = {k: len(v) for k, v in (state.get("routes") or {}).items()}
    summary["n_incidents"] = len(state.get("incidents") or [])
    summary["n_anomalies"] = len(state.get("anomalies") or [])
    summary["scorecard_main"] = (state.get("scorecard") or {}).get("by_failure_moment")
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return {"trace": [f"report: wrote {out / 'run_summary.json'}"]}


def after_agent1(state: LogPulseState) -> str:
    return "anomaly_detector" if state.get("agent1_status") == "ok" else "report"


def after_agent2(state: LogPulseState) -> str:
    """Quiet period: nothing to correlate."""
    return "correlator" if state.get("anomalies") else "report"


def after_agent3(state: LogPulseState) -> str:
    return "risk" if state.get("incidents") else "report"


def after_checker(state: LogPulseState) -> str:
    """Loop back to the recommender while problems remain, at most max_retries repair rounds."""
    cfg = state.get("rec_config") or rec_run.Config()
    return "recommender" if state.get("rec_problems") and (state.get("rec_round") or 0) <= cfg.max_retries else "report"


def build_graph():
    g = StateGraph(LogPulseState)
    g.add_node("log_analyst", log_analyst_node)
    g.add_node("anomaly_detector", anomaly_detector_node)
    g.add_node("correlator", correlator_node)
    g.add_node("risk", risk_node)
    g.add_node("recommender", recommender_node)
    g.add_node("checker", checker_node)
    g.add_node("report", report_node)
    g.add_edge(START, "log_analyst")
    g.add_conditional_edges("log_analyst", after_agent1, {"anomaly_detector": "anomaly_detector", "report": "report"})
    g.add_conditional_edges("anomaly_detector", after_agent2, {"correlator": "correlator", "report": "report"})
    g.add_conditional_edges("correlator", after_agent3, {"risk": "risk", "report": "report"})
    g.add_edge("risk", "recommender")
    g.add_edge("recommender", "checker")
    g.add_conditional_edges("checker", after_checker, {"recommender": "recommender", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


def main():
    ap = argparse.ArgumentParser(description="LogPulse: Agent 1 -> Agent 2 in LangGraph")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/outputs")
    ap.add_argument("--raw-log", default=None)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--rebuild", action="store_true", help="re-run Agent 2")
    ap.add_argument("--rebuild-agent1", action="store_true", help="re-parse raw logs (needs --raw-log)")
    ap.add_argument("--train-frac", type=float, default=0.7)
    a = ap.parse_args()
    graph = build_graph()
    final = graph.invoke({"data_dir": a.data, "out_dir": a.out, "raw_log": a.raw_log, "max_lines": a.max_lines,
                          "rebuild": a.rebuild, "rebuild_agent1": a.rebuild_agent1,
                          "config": Config(train_fraction=a.train_frac), "trace": []})
    print("\n".join(final["trace"]))
    if final.get("error"):
        print("ERROR:", final["error"])
        return
    print("\nAgent 1 profile:", json.dumps(final["profile"], indent=1, default=str))
    print("\nAgent 2 decisions:\n  " + "\n  ".join(final["detection_decisions"]))
    print("\nScorecard (failure moments):", json.dumps(final["scorecard"].get("by_failure_moment"), indent=1))


if __name__ == "__main__":
    main()
