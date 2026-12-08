"""End-to-end: parsed table -> episodes -> grid -> detector + predictor -> evaluation -> files.

Outputs (in out_dir):
  episodes.csv              failure episodes (from dataset labels; evaluation only)
  anomalies.json            Day-1 early-warning anomalies with evidence log ids
  suppressed_load_spikes.json
  metrics.json              episode-level precision / recall / lead time / false alarms per day
  risk_alerts.csv           test-period alerts from the predictor with risk level + "why"
  precursor_templates.csv   templates over-represented in the hour before failures (train period)
  feature_importance.json, model.joblib, charts/*.png, day1_findings.md
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from ingestion.log_loader import fetch_lines
from model.charts import checkpoint_charts
from model.detector import attach_evidence, extract_anomalies
from model.episodes import build_episodes, episode_overview
from model.evaluate import alerts_frame
from model.features import FEATURE_NAMES, build_grid
from model.predictor import explain_cells, train_predictor

log = logging.getLogger(__name__)


def precursor_templates(table: pd.DataFrame, grid, templates: pd.DataFrame, min_count: int = 5, top: int = 15):
    """Templates much more frequent in the horizon BEFORE failures than elsewhere (train period only)."""
    ok = table[table["parse_ok"] & table["ts_epoch"].notna()]
    rc = pd.Categorical(ok["rack"], categories=grid.racks).codes
    w = ((ok["ts_epoch"].to_numpy() - grid.t0) // grid.step).astype(np.int64)
    inside = (w >= 0) & (w < grid.train_end_t - grid.horizon_w) & (rc >= 0)
    rc, w, tid = rc[inside], w[inside], ok["tid"].to_numpy()[inside]
    base = grid.elig[rc, w]
    pre = base & grid.y[rc, w]
    if pre.sum() == 0:
        return pd.DataFrame(columns=["event_id", "event_template", "pre_failure_count", "baseline_count", "lift"])
    c_pre = pd.Series(tid[pre]).value_counts()
    c_base = pd.Series(tid[base]).value_counts()
    df = pd.DataFrame({"pre_failure_count": c_pre, "baseline_count": c_base}).fillna(0)
    df = df[df["pre_failure_count"] >= min_count]
    df["lift"] = (df["pre_failure_count"] / pre.sum()) / (df["baseline_count"].clip(lower=1) / base.sum())
    df = df.sort_values("lift", ascending=False).head(top).rename_axis("event_id").reset_index()
    df["event_template"] = df["event_id"].map(dict(zip(templates["event_id"], templates["event_template"])))
    return df[["event_id", "event_template", "pre_failure_count", "baseline_count", "lift"]]


def run_training(table: pd.DataFrame, templates: pd.DataFrame, profile: Dict, out_dir, source_path: Optional[str] = None,
                 freq_min: int = 5, horizon_min: int = 60, gap_min: int = 30, scope: str = "rack",
                 train_frac: float = 0.7, robust: bool = True, charts: bool = True, fa_budget: float = 3.0) -> Dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    episodes = build_episodes(table, gap_min, scope)
    overview = episode_overview(episodes)
    log.info("episodes: %s", overview)
    episodes.to_csv(out / "episodes.csv", index=False)
    if overview["n_episodes"] < 5:
        raise ValueError(f"Only {overview['n_episodes']} failure episodes: too few to train/evaluate. "
                         "Use more data (raise --max-lines) or a smaller --gap-min.")

    grid = build_grid(table, episodes, freq_min, horizon_min, gap_min, train_frac, robust=robust)
    result = train_predictor(grid, fa_budget=fa_budget)
    thr = result["threshold"]
    b = result["metrics"]["protocol"]

    # ---- Day-1 anomalies with evidence
    anomalies, spikes = extract_anomalies(grid, thr=4.0)
    attach_evidence(anomalies, table, grid)
    if source_path and Path(source_path).exists():
        wanted = [e["line_no"] for a in anomalies[:300] for e in a.get("evidence", [])]
        lines = fetch_lines(source_path, wanted)
        for a in anomalies:
            for e in a.get("evidence", []):
                e["message"] = lines.get(e["line_no"])
    (out / "anomalies.json").write_text(json.dumps(anomalies, indent=1, default=str), encoding="utf-8")
    (out / "suppressed_load_spikes.json").write_text(json.dumps(spikes, indent=1, default=str), encoding="utf-8")

    # ---- predictor alerts on the test period with explanations
    alerts = alerts_frame(result["S"], grid, thr, b["test_lo"], b["test_hi"])
    if len(alerts):
        rr = np.array([grid.racks.index(r) for r in alerts["rack"]])
        alerts["risk_level"] = np.where(alerts["score"] >= thr, "High", "Medium")
        alerts["horizon_min"] = grid.horizon_w * grid.freq_min
        alerts["why"] = explain_cells(grid, result["ref_stats"], rr, alerts["t"].to_numpy())
    alerts.drop(columns=["t"], errors="ignore").to_csv(out / "risk_alerts.csv", index=False)

    prec = precursor_templates(table, grid, templates)
    prec.to_csv(out / "precursor_templates.csv", index=False)
    (out / "feature_importance.json").write_text(json.dumps(result["importance"], indent=2), encoding="utf-8")
    joblib.dump({"model": result["model"], "features": FEATURE_NAMES, "threshold": thr,
                 "freq_min": freq_min, "horizon_min": horizon_min}, out / "model.joblib")

    metrics = {"dataset_profile": profile, "episodes": overview,
               "episode_scope": scope, "episode_gap_min": gap_min,
               "n_anomalies_day1": len(anomalies), "n_suppressed_load_spikes": len(spikes),
               "anomalies_during_failure_episodes": int(sum(a["during_failure_episode"] for a in anomalies)),
               **result["metrics"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    if charts:
        checkpoint_charts(table, episodes, templates, out / "charts")
    _write_findings(out / "day1_findings.md", metrics, prec, anomalies, spikes, result["importance"])
    return metrics


def _fmt(m: Dict) -> str:
    return (f"precision {m['precision']:.2f} | recall(scorable) {m['recall_scorable']:.2f} "
            f"(all {m['recall_all']:.2f}) | median lead {m['median_lead_min']} min | "
            f"false alarms/day {m['false_alarms_per_day']} | precision lift x{m['precision_lift']}")


def _write_findings(path: Path, m: Dict, prec: pd.DataFrame, anomalies, spikes, importance) -> None:
    p, t = m["dataset_profile"], m["test"]
    lines = [
        "# Day 1 findings (auto-generated: read it, then edit it)", "",
        "## Dataset profile",
        f"- {p['lines_read']:,} lines, {p['span_days']} days, {p['n_racks']} racks, {p['n_templates']} templates "
        f"({p['template_backend']}), alert lines {p['alert_pct']}%.",
        f"- Parse failures: {p['parse_failures']} ({100 * p['parse_failure_rate']:.4f}%).",
        f"- Failure episodes ({m['episode_scope']} scope, {m['episode_gap_min']} min quiet gap): {m['episodes']}", "",
        "## Early warnings (Day 1 detector, no labels used)",
        f"- {m['n_anomalies_day1']} anomalies flagged ({m['anomalies_during_failure_episodes']} while a failure was already in progress).",
        f"- {m['n_suppressed_load_spikes']} load spikes suppressed (high volume, normal errors/novelty) - see suppressed_load_spikes.json.", "",
        "## Held-out test period (last 30% of the timeline)",
        f"- **Predictor (GBM):** {_fmt(t['gbm_predictor'])}",
        f"- Naive error-count rule: {_fmt(t['naive_error_count'])}",
        f"- Robust-z detector (z>4, spikes suppressed): {_fmt(t['robust_z_detector_z4'])}",
        f"- Robust-z WITHOUT spike suppression: {_fmt(t['robust_z_without_spike_suppression'])}", "",
        "## Templates over-represented in the hour before failures (train period)",
    ]
    for r in prec.head(8).itertuples():
        lines.append(f"- {r.event_id} (lift x{r.lift:.1f}, n={int(r.pre_failure_count)}): {r.event_template}")
    lines += ["", "## Most useful features", ", ".join(f"{k}" for k in list(importance)[:6]) or "n/a", "",
              "## Caveats", "- Labels are dataset alert tags; 'episode' is our grouping of them.",
              "- Episodes where the rack logged nothing before the start are not scorable.",
              "- Timestamps: BGL epoch column treated as UTC."]
    path.write_text("\n".join(lines), encoding="utf-8")
