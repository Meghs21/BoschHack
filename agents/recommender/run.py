"""Agent 5 entry points: recommender + evidence checker, with a repair loop.

    python -m agents.recommender.run [--data data/processed] [--out data/outputs]

Graph:  risk -> recommender -> checker -(problems, round < max)-> recommender (repair) -> checker ... -> report
  round 1 repair: rebuild each failing claim from the source (Agent 3 thread record / logs.parquet)
  round 2 repair: drop claims that still fail, re-render the actions from what is left, mark the record
Reads Agent 3 incidents + Agent 4 risk + Agent 1 logs/templates. Reads no labels.
Writes recommendations.json, recommendation_decisions.json, evidence_check.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import polars as pl

from .check import check, cited_ids, lookup, recount
from .recommend import VERSION, Config, category_lines, hardware_templates, recommend, rerender


def _load(state: dict):
    data = Path(state.get("data_dir", "data/processed"))
    out = Path(state.get("out_dir", "data/outputs"))
    incidents = state.get("incidents")
    if incidents is None and (out / "incidents.json").exists():
        incidents = json.loads((out / "incidents.json").read_text(encoding="utf-8"))
    risks = state.get("risks")
    if risks is None and (out / "risk.json").exists():
        risks = json.loads((out / "risk.json").read_text(encoding="utf-8"))
    tp = data / "templates.parquet"
    templates = dict(pl.read_parquet(tp, columns=["template_id", "template"]).iter_rows()) if tp.exists() else {}
    return data, out, incidents or [], {r["incident_id"]: r for r in risks or []}, templates


def build(state: dict, only: set | None = None, cfg: Config | None = None) -> list[dict]:
    """Recommendations from the source (Agent 3 incidents, Agent 4 risk, logs). `only` = incident ids to (re)build."""
    data, _, incidents, risks, templates = _load(state)
    cfg = cfg or state.get("rec_config") or Config()
    xs = [x for x in incidents if only is None or x["incident_id"] in only]
    hw = hardware_templates(templates, cfg)
    lines = category_lines(xs, data / "logs.parquet", tuple(hw))
    per = {k: g for (k,), g in lines.partition_by("incident_id", as_dict=True).items()} if lines.height else {}
    empty = lines.clear()
    recs = [recommend(x, risks.get(x["incident_id"]), per.get(x["incident_id"], empty), {}, cfg, hw, templates) for x in xs]
    msgs = lookup({c["log_id"] for r in recs for c in r["claims"]}, data / "logs.parquet")   # hardware names come from cited lines
    by = {x["incident_id"]: x for x in xs}
    return [rerender(r, by[r["incident_id"]], {k: v["message"] for k, v in msgs.items()}) for r in recs]


def check_all(state: dict, recs: list[dict]) -> list[dict]:
    data, _, incidents, _, templates = _load(state)
    by = {x["incident_id"]: x for x in incidents}
    lines = lookup(cited_ids(recs, by), data / "logs.parquet")
    counts = recount(recs, by, data / "logs.parquet")
    return [p for r in recs for p in check(r, by[r["incident_id"]], lines, templates, counts.get(r["incident_id"], {}))]


def repair(state: dict, recs: list[dict], problems: list[dict], rnd: int) -> list[dict]:
    """Round 1: rebuild the failing recommendations from the source. Round 2: drop the claims that still fail; if the
    hardware-first evidence is dropped, the category falls back to the symptom (rebuilt without that rule)."""
    data, _, incidents, _, _ = _load(state)
    cfg = state.get("rec_config") or Config()
    by = {x["incident_id"]: x for x in incidents}
    bad: dict = {}
    for p in problems:
        bad.setdefault(p["incident_id"], set()).add(p["claim"])
    if rnd == 1:
        fresh = {r["incident_id"]: r for r in build(state, set(bad), cfg)}
        return [fresh.get(r["incident_id"], r) for r in recs]
    out = []
    for r in recs:
        if r["incident_id"] not in bad:
            out.append(r); continue
        x, idx = by[r["incident_id"]], bad[r["incident_id"]] - {None}
        drop = [c | {"why": f"failed the evidence check {rnd}x"} for i, c in enumerate(r["claims"]) if i in idx]
        if any(c["kind"] == "precursor" for c in drop):
            r = build(state, {r["incident_id"]}, replace(cfg, hardware_first=()))[0]
            drop = [c for c in drop if c["kind"] == "precursor"]
        claims = [c for c in r["claims"] if not any(c == {k: v for k, v in d.items() if k != "why"} for d in drop)]
        r2 = r | {"claims": claims, "dropped_claims": list(r["dropped_claims"]) + drop}
        msgs = lookup({c["log_id"] for c in claims}, data / "logs.parquet")
        out.append(rerender(r2, x, {k: v["message"] for k, v in msgs.items()}))
    return out


def finish(recs: list[dict], problems: list[dict], rounds: int) -> list[dict]:
    still = {p["incident_id"] for p in problems}
    return [r | {"verified": r["incident_id"] not in still, "check_rounds": rounds} for r in recs]


def decisions(recs: list[dict], history: list[dict]) -> list[str]:
    cats = Counter(r["category"] for r in recs)
    pri = Counter(r["risk_now"] for r in recs)
    return [f"{len(recs)} recommendations ({VERSION}): " + ", ".join(f"{k} {v}" for k, v in cats.most_common()),
            "priority: " + ", ".join(f"{k} {pri.get(k, 0)}" for k in ("High", "Med", "Low")),
            f"claims: {sum(len(r['claims']) for r in recs)} cited log lines; evidence check rounds: "
            + "; ".join(f"round {h['round']}: {h['problems']} problems" for h in history),
            f"verified {sum(bool(r['verified']) for r in recs)} / {len(recs)}; claims dropped {sum(len(r['dropped_claims']) for r in recs)}"]


def write(out: Path, recs: list[dict], history: list[dict]) -> list[str]:
    dec = decisions(recs, history)
    out.mkdir(parents=True, exist_ok=True)
    (out / "recommendations.json").write_text(json.dumps(recs, indent=1, default=str), encoding="utf-8")
    (out / "recommendation_decisions.json").write_text(json.dumps(dec, indent=1), encoding="utf-8")
    (out / "evidence_check.json").write_text(json.dumps(history, indent=1, default=str), encoding="utf-8")
    return dec


def run(state: dict) -> dict:
    """Whole loop without the graph (CLI / tests). The graph runs the same steps as separate nodes."""
    cfg = state.get("rec_config") or Config()
    recs, history = build(state), []
    for rnd in range(cfg.max_retries + 1):
        problems = check_all(state, recs)
        history.append({"round": rnd, "problems": len(problems), "examples": problems[:20]})
        if not problems or rnd == cfg.max_retries:
            break
        recs = repair(state, recs, problems, rnd + 1)
    recs = finish(recs, problems, len(history))
    return {"recommendations": recs, "rec_decisions": write(Path(state.get("out_dir", "data/outputs")), recs, history),
            "rec_history": history}


def main():
    ap = argparse.ArgumentParser(description="Agent 5: recommendations + evidence check")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/outputs")
    a = ap.parse_args()
    print("\n".join(run({"data_dir": a.data, "out_dir": a.out})["rec_decisions"]))


if __name__ == "__main__":
    main()
