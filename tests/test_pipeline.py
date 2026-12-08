"""End-to-end tests. The BGL-format file here is SYNTHETIC (scripts/synth_bgl.py): these tests
prove the code is correct and leak-free, they say nothing about accuracy on real data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent1 import run_agent1
from model.data_prep import build_bgl_table, load_table, save_table
from model.episodes import build_episodes
from model.features import FEATURE_NAMES, build_grid
from scripts.synth_bgl import generate

SAMPLES = Path(__file__).resolve().parents[1] / "data/raw/samples"


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    path = d / "synthetic_bgl.log"
    generate(path, days=12, n_racks=8, n_episodes=30, seed=1)
    table, templates, profile = build_bgl_table(path, backend="mini")
    return path, table, templates, profile


def test_agent1_stats_are_consistent_on_real_sample(tmp_path):
    r = run_agent1(SAMPLES / "BGL_2k.log", out_dir=tmp_path / "o", backend="mini", plots=True)
    s = r.summary
    assert s["total_records"] == 2000 == s["parsed_success"] + s["parsed_partial"] + s["parse_failed"]
    assert sum(s["severity_distribution"].values()) == s["parsed_success"] + s["parsed_partial"]
    assert r.templates["count"].sum() == s["parsed_success"] + s["parsed_partial"]
    assert r.window_features()["total_events"].sum() == s["parsed_success"]
    assert s["dataset_labels"] == {"normal": 1857, "abnormal": 143}  # as counted in the LogHub sample
    for f in ["events.csv", "events.jsonl", "templates.csv", "window_features.csv", "summary.json",
              "summary.txt", "parse_failures.csv", "templates_registry.json", "plots/events_over_time.png"]:
        assert (tmp_path / "o" / f).exists(), f
    first = json.loads((tmp_path / "o/events.jsonl").read_text().splitlines()[0])
    assert {"dataset", "timestamp", "source", "component", "severity", "event_id", "event_template",
            "parameters", "raw_message", "label", "parse_status"} <= set(first)
    ev = r.evidence(severity="FATAL", limit=2)
    assert len(ev) == 2 and ev[0]["raw_message"].count(" FATAL ") == 1


def test_agent1_openstack_sample(tmp_path):
    r = run_agent1(SAMPLES / "OpenStack_2k.log", out_dir=tmp_path / "o", backend="mini", plots=False)
    assert r.dataset == "openstack" and r.summary["parse_failed"] == 0
    assert r.summary["dataset_labels"] == {}  # no labels in this file -> none invented


def test_malformed_lines_survive_the_whole_pipeline(synth):
    _, table, _, profile = synth
    assert profile["parse_failures"] >= 3 and len(table) == profile["lines_read"]
    assert (~table["parse_ok"]).sum() == profile["parse_failures"]
    assert table.loc[~table["parse_ok"], "tid"].isna().all()


def test_table_round_trip(synth, tmp_path):
    _, table, templates, profile = synth
    save_table(table, templates, profile, tmp_path)
    t2, tpl2, p2 = load_table(tmp_path)
    assert len(t2) == len(table) and t2["is_alert"].sum() == table["is_alert"].sum()


def test_episodes(synth):
    _, table, _, _ = synth
    eps = build_episodes(table, gap_min=30)
    assert 20 <= len(eps) <= 40
    assert (eps["end_epoch"] >= eps["start_epoch"]).all() and eps["episode_id"].is_unique


def test_features_never_use_labels():
    assert not any("alert" in n or "label" in n for n in FEATURE_NAMES)


def test_features_are_causal(synth):
    """Deleting every log line after time T must not change any feature before T."""
    _, table, _, _ = synth
    eps = build_episodes(table)
    full = build_grid(table, eps, train_end_t=1000)
    cut = full.t0 + 600 * full.step  # window 600
    short = build_grid(table[table["ts_epoch"] < cut], eps, train_end_t=1000)
    assert full.racks == short.racks and full.t0 == short.t0
    for name in FEATURE_NAMES:
        a, b = full.feats[name][:, :599], short.feats[name][:, :599]
        assert np.allclose(a, b, atol=1e-5), f"feature {name} depends on the future"


def test_eligibility_excludes_ongoing_failures(synth):
    _, table, _, _ = synth
    g = build_grid(table, build_episodes(table))
    assert not (g.elig & g.active).any()
    assert not (g.elig & (g.counts["alert"] > 0)).any()
    assert not g.elig[:, -g.horizon_w:].any()  # last windows have an incomplete horizon


def test_full_training_run_produces_all_outputs(synth, tmp_path):
    from model.pipeline import run_training

    path, table, templates, profile = synth
    m = run_training(table, templates, profile, tmp_path, str(path), robust=True, charts=True)
    for f in ["metrics.json", "anomalies.json", "suppressed_load_spikes.json", "risk_alerts.csv", "episodes.csv",
              "precursor_templates.csv", "feature_importance.json", "model.joblib", "day1_findings.md",
              "charts/1_volume_per_day.png", "charts/4_top_templates_normal_vs_alert.png"]:
        assert (tmp_path / f).exists(), f
    t = m["test"]["gbm_predictor"]
    assert 0 <= t["precision"] <= 1 and 0 <= t["recall_all"] <= 1 and t["n_episodes"] > 0
    # protocol: test period strictly after train period, with a horizon gap
    p = m["protocol"]
    assert p["val_hi"] <= p["test_lo"] - 12 + 0 and p["fit_end"] < p["val_lo"]
    an = json.loads((tmp_path / "anomalies.json").read_text())
    assert all("evidence" in a for a in an)
    if an:
        assert an[0]["evidence"] == [] or "message" in an[0]["evidence"][0]
