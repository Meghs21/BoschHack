"""End-to-end scorecard: the WHOLE pipeline as one product, on the DEV-TEST period (hold-out sealed).

    python -m evaluation.evaluate_pipeline              -> data/outputs/pipeline_scorecard.json / .md
    python -m evaluation.evaluate_pipeline --replay     + live replay check (reruns Agents 2-4 on data cut at a date, ~5 min)

1. Funnel       every real failure moment (strict rules: episodes starting < 10 min apart) followed through the pipeline:
                Agent 2 alert on a failing rack -> inside an Agent 3 incident -> that incident's Agent 4 band.
2. Time         minutes from failure start to (a) the first alert on a failing rack, (b) the incident's risk decision.
                Negative = before the failure started (early warning).
3. Workload     what an operator would face per day: log lines -> error lines -> suspicious lines -> rack alerts
                -> incidents -> High / Med / Low.
4. Ablation     each stage's items per day, share of failures they cover, share of items that touch a real failure.
5. Replay       (optional) Agents 2-4 rerun on data cut at a date must give the same results before that date:
                proof the pipeline works live, not only with hindsight.
Labels are used here for grading only.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from agents.anomaly_detector.config import Config as C2
from agents.anomaly_detector.detect import to_events
from evaluation.early_warnings import split_time

DATA, OUT = Path("data/processed"), Path("data/outputs")
LEAD, SLACK, MOMENT_GAP = timedelta(minutes=60), timedelta(minutes=5), timedelta(minutes=10)


def T(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


# ---------------------------------------------------------------- inputs
def moments(start, end) -> list[dict]:
    """Strict failure moments: rack episodes starting within 10 min of each other."""
    ep = pl.read_parquet(DATA / "failure_episodes.parquet")
    if ep.schema["start"].time_zone is None:
        ep = ep.with_columns(pl.col("start", "end").dt.replace_time_zone("UTC"))
    ep = ep.filter((pl.col("start") >= start) & (pl.col("start") < end)).sort("start")
    out: list[dict] = []
    for r in ep.iter_rows(named=True):
        if not out or r["start"] - out[-1]["last_start"] > MOMENT_GAP:
            out.append({"start": r["start"], "last_start": r["start"], "episodes": []})
        out[-1]["last_start"] = r["start"]
        out[-1]["episodes"].append((r["main_rack"], r["start"], r["end"]))
    return out


def alerts(scores: Path = OUT / "scores.parquet") -> pl.DataFrame:
    w = pl.read_parquet(scores, columns=["rack", "ts", "z_max", "flag", "serious"])
    return to_events(w, C2()).select("rack", "alert_time", "level")


# ---------------------------------------------------------------- 1 + 2: funnel and time to notice
def funnel(moms: list[dict], al: pl.DataFrame, incs: list[dict], risk: dict) -> dict:
    by_rack: dict = {}
    for r, t in zip(al["rack"].to_list(), al["alert_time"].to_list()):
        by_rack.setdefault(r, []).append(t)
    rows = []
    for m in moms:
        det_t = [t for rack, s, e in m["episodes"] for t in by_rack.get(rack, []) if s - LEAD <= t <= e + SLACK]
        match = [x for x in incs
                 if any(rack in x["racks"] and T(x["start"]) - LEAD <= s <= T(x["end"]) for rack, s, _ in m["episodes"])]
        x = min(match, key=lambda i: i["start"]) if match else None
        rows.append({"detected": bool(det_t), "in_incident": x is not None,
                     "band": risk[x["incident_id"]]["risk"] if x else None,
                     "band_now": risk[x["incident_id"]].get("risk_now", risk[x["incident_id"]]["risk"]) if x else None,
                     "first_alert_min": round((min(det_t) - m["start"]).total_seconds() / 60, 1) if det_t else None,
                     "decision_min": round((T(risk[x["incident_id"]]["decided_at"]) - m["start"]).total_seconds() / 60, 1) if x else None,
                     "incident_id": x["incident_id"] if x else None})
    n = len(rows)
    share = lambda f: round(sum(map(f, rows)) / max(n, 1), 3)
    a = np.array([r["first_alert_min"] for r in rows if r["first_alert_min"] is not None])
    d = np.array([r["decision_min"] for r in rows if r["decision_min"] is not None])
    q = lambda v, p: round(float(np.quantile(v, p)), 1) if len(v) else None
    return {
        "failure_moments": n,
        "funnel": {"detected_by_agent2": share(lambda r: r["detected"]),
                   "inside_an_incident": share(lambda r: r["in_incident"]),
                   "incident_rated_high": share(lambda r: r["band"] == "High"),
                   "incident_rated_med_or_high": share(lambda r: r["band"] in ("Med", "High")),
                   "incident_med_or_high_by_its_end": share(lambda r: r["band_now"] in ("Med", "High")),
                   "lost_between_agent2_and_agent3": share(lambda r: r["detected"] and not r["in_incident"]),
                   "never_detected": share(lambda r: not r["detected"] and not r["in_incident"])},
        "band_of_failures": {b: share(lambda r, b=b: r["band"] == b) for b in ("High", "Med", "Low")},
        "minutes_from_failure_start": {
            "first_alert": {"median": q(a, 0.5), "p90": q(a, 0.9), "share_before_start": round(float((a < 0).mean()), 3) if len(a) else None},
            "risk_decision": {"median": q(d, 0.5), "p90": q(d, 0.9), "share_before_start": round(float((d < 0).mean()), 3) if len(d) else None}},
        "_rows": rows,
    }


# ---------------------------------------------------------------- 3: workload
def workload(start, end, al: pl.DataFrame, incs: list[dict], risk: dict) -> dict:
    days = (end - start).total_seconds() / 86400
    harmless = pl.read_csv(OUT / "harmless_templates.csv")["template_id"].to_list()
    c = (pl.scan_parquet(DATA / "logs.parquet").filter((pl.col("ts") >= start) & (pl.col("ts") < end))
         .select(pl.len().alias("lines"), pl.col("is_error").sum().alias("errors"),
                 (pl.col("is_error") & ~pl.col("template_id").is_in(harmless)).sum().alias("susp")).collect().row(0, named=True))
    a = al.filter((pl.col("alert_time") >= start) & (pl.col("alert_time") < end))
    am = int(np.sum(np.r_[True, np.diff(np.sort(a["alert_time"].to_numpy())) > np.timedelta64(10, "m")])) if a.height else 0
    bands = [risk[x["incident_id"]]["risk"] for x in incs]
    per = lambda v: round(v / days, 2)
    return {"days": round(days, 1), "per_day": {
        "log_lines": per(c["lines"]), "error_lines": per(c["errors"]), "suspicious_error_lines": per(c["susp"]),
        "agent2_rack_alerts": per(a.height), "agent2_alert_moments": per(am), "agent3_incidents": per(len(incs)),
        "agent4_high": per(bands.count("High")), "agent4_med": per(bands.count("Med")), "agent4_low": per(bands.count("Low"))}}


# ---------------------------------------------------------------- 4: ablation (what each stage adds)
def ablation(moms: list[dict], fun: dict, al: pl.DataFrame, incs: list[dict], risk: dict, start, end, by_window: dict) -> dict:
    days = (end - start).total_seconds() / 86400
    eps = [(rack, s, e) for m in moms for rack, s, e in m["episodes"]]

    def inc_real(x):
        return any(rack in x["racks"] and T(x["start"]) - LEAD <= s <= T(x["end"]) for rack, s, _ in eps)

    def alert_real(rack, t):
        return any(r == rack and s - LEAD <= t <= e + SLACK for r, s, e in eps)

    a = al.filter((pl.col("alert_time") >= start) & (pl.col("alert_time") < end))
    rows = fun["_rows"]
    cover = lambda f: round(sum(map(f, rows)) / max(len(rows), 1), 3)
    out = {"no pipeline: every rack-window with an error line": {
        "items_per_day": round((by_window["any_error_line"]["tp"] + by_window["any_error_line"]["fp"]) / days, 1),
        "failures_covered": by_window["any_error_line"]["recall"], "items_on_a_real_failure": by_window["any_error_line"]["precision"],
        "note": "window-level scoring (labels per window), shown for scale"}}
    out["Agent 2 only: rack alerts"] = {"items_per_day": round(a.height / days, 1),
                                        "failures_covered": cover(lambda r: r["detected"]),
                                        "items_on_a_real_failure": round(float(np.mean([alert_real(r, t) for r, t in a.select("rack", "alert_time").iter_rows()])), 3)}
    for name, keep in (("+ Agent 3: incidents", ("High", "Med", "Low")), ("+ Agent 4: High + Med only", ("High", "Med")),
                       ("+ Agent 4: High only", ("High",))):
        sel = [x for x in incs if risk[x["incident_id"]]["risk"] in keep]
        out[name] = {"items_per_day": round(len(sel) / days, 2),
                     "failures_covered": cover(lambda r, k=keep: r["band"] in k),
                     "items_on_a_real_failure": round(float(np.mean([inc_real(x) for x in sel])), 3) if sel else None}
    return out


# ---------------------------------------------------------------- 5: live replay
def replay(cut: datetime, tmp: Path) -> dict:
    """Rerun Agents 2-4 on data with ts < cut (training split frozen as in live use) and compare with the full run."""
    import shutil
    from agents.anomaly_detector import run as a2
    from agents.correlator import run as a3
    from agents.risk import run as a4
    from agents.risk.config import Config as C4
    from evaluation.periods import train_split

    split, t1 = train_split(DATA / "windows_5m_rack.parquet")
    d, o = tmp / "data", tmp / "out"
    shutil.rmtree(tmp, ignore_errors=True)
    d.mkdir(parents=True)
    pl.scan_parquet(DATA / "logs.parquet").filter(pl.col("ts") < cut).sink_parquet(d / "logs.parquet")
    w = pl.read_parquet(DATA / "windows_5m_rack.parquet").filter(pl.col("ts") < cut)
    w.write_parquet(d / "windows_5m_rack.parquet")
    shutil.copy(DATA / "templates.parquet", d / "templates.parquet")
    # keep the SAME training split: in live use the trained parts (harmless list, z threshold, rate table) are frozen
    c0, c1 = w.filter(pl.col("rack") != "UNKNOWN")["ts"].min(), w.filter(pl.col("rack") != "UNKNOWN")["ts"].max()
    frac = ((split - c0) / timedelta(minutes=5) + 0.5) / ((c1 - c0) / timedelta(minutes=5))
    assert train_split(d / "windows_5m_rack.parquet", frac)[0] == split, "could not reproduce the training split"
    r2 = a2.run({"data_dir": str(d), "out_dir": str(o), "rebuild": True, "config": C2(train_fraction=frac)})
    r3 = a3.run({"data_dir": str(d), "out_dir": str(o)})
    r4 = a4.run({"data_dir": str(d), "out_dir": str(o), "incidents": r3["incidents"], "risk_config": C4(train_fraction=frac)})

    safe = cut - timedelta(minutes=70)        # an incident can still grow for 60 min after its last window
    full_f = pl.read_parquet(OUT / "scores.parquet", columns=["rack", "ts", "flag"]).filter(pl.col("ts") < cut)
    cut_f = pl.read_parquet(o / "scores.parquet", columns=["rack", "ts", "flag"])
    j = full_f.join(cut_f, on=["rack", "ts"], how="inner", suffix="_cut")
    key = lambda x: (x["start"], tuple(x["racks"]))
    full_i = {key(x): x for x in json.loads((OUT / "incidents.json").read_text(encoding="utf-8")) if T(x["end"]) <= safe}
    cut_i = {key(x): x for x in r3["incidents"] if T(x["end"]) <= safe}
    full_r = {r["decided_at"] + r["incident_id"]: r for r in json.loads((OUT / "risk.json").read_text(encoding="utf-8"))}
    ids_full = {key(x): x["incident_id"] for x in json.loads((OUT / "incidents.json").read_text(encoding="utf-8"))}
    ids_cut = {key(x): x["incident_id"] for x in r3["incidents"]}
    rf = {r["incident_id"]: r for r in json.loads((OUT / "risk.json").read_text(encoding="utf-8"))}
    rc = {r["incident_id"]: r for r in r4["risks"]}
    same_risk = [rf[ids_full[k]]["risk"] == rc[ids_cut[k]]["risk"] and rf[ids_full[k]]["hints"] == rc[ids_cut[k]]["hints"]
                 and rf[ids_full[k]].get("live") == rc[ids_cut[k]].get("live")
                 for k in full_i if k in cut_i]
    shutil.rmtree(tmp, ignore_errors=True)                      # temporary copy of the cut data
    return {"cut": str(cut), "windows_compared": j.height, "flag_mismatches": int((j["flag"] != j["flag_cut"]).sum()),
            "agent2_alerts_cut_run": len(r2["anomalies"]),
            "incidents_ended_before_cut_minus_70min": {"full": len(full_i), "cut": len(cut_i),
                                                        "identical": len(set(full_i) & set(cut_i))},
            "risk_identical": f"{sum(same_risk)}/{len(same_risk)}"}


# ---------------------------------------------------------------- report
def score_period(start, end, by_window: dict) -> dict:
    """Funnel, workload and ablation for incidents and failures starting in [start, end). by_window = that period's window scores."""
    incs = [x for x in json.loads((OUT / "incidents.json").read_text(encoding="utf-8")) if start <= T(x["start"]) < end]
    risk = {r["incident_id"]: r for r in json.loads((OUT / "risk.json").read_text(encoding="utf-8"))}
    al = alerts()
    moms = moments(start, end)
    fun = funnel(moms, al, incs, risk)
    res = {"period": [str(start), str(end)], **{k: v for k, v in fun.items() if k != "_rows"},
           "workload": workload(start, end, al, incs, risk),
           "ablation": ablation(moms, fun, al, incs, risk, start, end, by_window)}
    res["lost_examples"] = [r for r in fun["_rows"] if r["detected"] and not r["in_incident"]][:5]
    return res


def main(do_replay: bool = False, cut: str = "2005-12-01T00:00:00+00:00") -> dict:
    start, end = split_time()                                  # dev-test only, hold-out sealed
    res = score_period(start, end, json.loads((OUT / "scorecard.json").read_text())["by_window"])
    if do_replay:
        lost = res.pop("lost_examples")
        res["replay"] = replay(T(cut), Path("data/tmp_replay"))
        res["lost_examples"] = lost
    (OUT / "pipeline_scorecard.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (OUT / "pipeline_scorecard.md").write_text(to_md(res), encoding="utf-8")
    print(to_md(res))
    return res


def to_md(r: dict) -> str:
    f, w, t = r["funnel"], r["workload"]["per_day"], r["minutes_from_failure_start"]
    md = [f"# LogPulse end-to-end scorecard (dev-test {r['period'][0][:10]} → {r['period'][1][:10]}, hold-out sealed)", "",
          f"## 1. Failure funnel ({r['failure_moments']} real failure moments)", "| Step | Share of failures |", "|---|---|",
          f"| Agent 2 alerted on a failing rack | {f['detected_by_agent2']:.1%} |",
          f"| Inside an Agent 3 incident | {f['inside_an_incident']:.1%} |",
          f"| Incident rated Med or High by Agent 4 | {f['incident_rated_med_or_high']:.1%} |",
          f"| Incident rated High | {f['incident_rated_high']:.1%} |",
          f"| Med or High by the incident's end (live upgrades) | {f['incident_med_or_high_by_its_end']:.1%} |",
          f"| Lost between Agent 2 and 3 | {f['lost_between_agent2_and_agent3']:.1%} |",
          f"| Never detected | {f['never_detected']:.1%} |", "",
          "## 2. Time to notice (minutes from failure start; negative = before it)",
          "| | Median | Slowest 10% | Before the failure started |", "|---|---|---|---|"]
    for k, lab in (("first_alert", "First alert (Agent 2)"), ("risk_decision", "Risk decision (Agent 4)")):
        v = t[k]
        md.append(f"| {lab} | {v['median']} | {v['p90']} | {v['share_before_start']:.0%} |")
    md += ["", f"## 3. Operator workload per day ({r['workload']['days']} days)", "| Stage | Per day |", "|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v:,.0f} |" if v >= 100 else f"| {k.replace('_', ' ')} | {v:.2f} |" for k, v in w.items()]
    md += ["", "## 4. What each stage adds", "| View | Items/day | Failures covered | Items on a real failure |", "|---|---|---|---|"]
    md += [f"| {k} | {v['items_per_day']} | {v['failures_covered']:.1%} | "
           + (f"{v['items_on_a_real_failure']:.1%}" if v["items_on_a_real_failure"] is not None else "–") + " |"
           for k, v in r["ablation"].items()]
    if "replay" in r:
        p = r["replay"]
        md += ["", f"## 5. Live replay (Agents 2–4 rerun on data cut at {p['cut'][:10]})",
               f"- {p['windows_compared']:,} rack-windows compared: **{p['flag_mismatches']} flag mismatches**",
               f"- incidents that ended ≥ 70 min before the cut: full {p['incidents_ended_before_cut_minus_70min']['full']}, "
               f"cut {p['incidents_ended_before_cut_minus_70min']['cut']}, identical {p['incidents_ended_before_cut_minus_70min']['identical']}",
               f"- same risk, hints and live upgrades: {p['risk_identical']}"]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--cut", default="2005-12-01T00:00:00+00:00")
    a = ap.parse_args()
    main(a.replay, a.cut)
