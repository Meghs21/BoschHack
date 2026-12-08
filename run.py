"""LogPulse Agent 1 command line.

  python run.py synth  --out data/raw/synthetic_bgl.log            # smoke-test data (NOT real)
  python run.py parse  --input data/raw/BGL.log --out data/processed [--max-lines 200000]   # hand-off Parquet files
  python run.py train  --data data/processed --out outputs/bgl
  python run.py all    --input data/raw/BGL.log --max-lines 200000 --out outputs/bgl
  python run.py agent1 --input data/raw/samples/OpenStack_2k.log --out outputs/openstack
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _parse(a):
    from model.data_prep import build_bgl_table, save_table

    t = time.time()
    table, templates, profile = build_bgl_table(a.input, a.max_lines, a.skip_lines, backend=a.backend,
                                                sim_th=a.sim_th, registry_path=a.registry)
    save_table(table, templates, profile, a.data, a.gap_min, a.scope, a.freq_min)
    print(json.dumps({k: profile[k] for k in ("lines_read", "span_days", "alert_pct", "n_racks", "n_templates",
                                              "unique_masked_messages", "parse_failure_rate", "template_backend")}, indent=1))
    print(f"parsed in {time.time() - t:.0f}s -> {a.data}")
    return table, templates, profile


def _train(a, loaded=None):
    from model.data_prep import load_table
    from model.pipeline import run_training

    table, templates, profile = loaded or load_table(a.data)
    metrics = run_training(table, templates, profile, a.out, a.source or profile.get("source_path"),
                           a.freq_min, a.horizon_min, a.gap_min, a.scope, a.train_frac, not a.no_robust_z,
                           fa_budget=a.fa_budget)
    t = metrics["test"]
    print(json.dumps({"episodes": metrics["episodes"]["n_episodes"], "test_gbm": t["gbm_predictor"],
                      "test_naive": t["naive_error_count"], "test_robust_z": t["robust_z_detector_z4"]}, indent=1, default=str))
    print("wrote results to", a.out, "(see day1_findings.md)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_parse(p):
        p.add_argument("--max-lines", type=int, default=None)
        p.add_argument("--skip-lines", type=int, default=0)
        p.add_argument("--backend", default="auto", choices=["auto", "drain3", "mini"])
        p.add_argument("--sim-th", type=float, default=0.5, help="Drain similarity (0.4 = fewer templates, 0.6 = more)")
        p.add_argument("--registry", default=None, help="templates_registry.json to keep event ids stable across runs")

    def common_episode(p):
        p.add_argument("--freq-min", type=int, default=5, help="window size in minutes")
        p.add_argument("--gap-min", type=int, default=30, help="quiet minutes that end a failure episode")
        p.add_argument("--scope", default="rack", choices=["rack", "global"],
                       help="episodes per rack (default) or all racks merged; written to profile.json")

    def common_train(p):
        p.add_argument("--horizon-min", type=int, default=60)
        p.add_argument("--train-frac", type=float, default=0.7)
        p.add_argument("--no-robust-z", action="store_true", help="skip rolling-quantile z features (faster)")
        p.add_argument("--fa-budget", type=float, default=3.0,
                       help="max false alarms per day allowed when choosing the alert threshold on validation")
        p.add_argument("--source", default=None, help="raw log path, used to print evidence lines")

    s = sub.add_parser("synth"); s.add_argument("--out", default="data/raw/synthetic_bgl.log")
    s.add_argument("--days", type=int, default=30); s.add_argument("--racks", type=int, default=16)
    s.add_argument("--episodes", type=int, default=60)

    p = sub.add_parser("parse"); p.add_argument("--input", required=True); p.add_argument("--out", dest="data", default="data/processed")
    common_parse(p); common_episode(p)
    t = sub.add_parser("train"); t.add_argument("--data", default="data/processed"); t.add_argument("--out", default="outputs/bgl")
    common_train(t); common_episode(t)
    al = sub.add_parser("all"); al.add_argument("--input", required=True); al.add_argument("--data", default="data/processed")
    al.add_argument("--out", default="outputs/bgl"); common_parse(al); common_train(al); common_episode(al)
    ag = sub.add_parser("agent1"); ag.add_argument("--input", required=True); ag.add_argument("--dataset", default=None)
    ag.add_argument("--out", default="outputs/agent1"); ag.add_argument("--window", default="5min")
    ag.add_argument("--drop-duplicates", action="store_true"); common_parse(ag)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.cmd == "synth":
        from scripts.synth_bgl import generate
        print(generate(a.out, a.days, a.racks, a.episodes), "lines ->", a.out)
    elif a.cmd == "parse":
        _parse(a)
    elif a.cmd == "train":
        _train(a)
    elif a.cmd == "all":
        _train(a, _parse(a))
    elif a.cmd == "agent1":
        from agent1 import run_agent1
        r = run_agent1(a.input, a.dataset, a.out, a.max_lines, a.skip_lines, a.window,
                       drop_duplicates=a.drop_duplicates, registry_path=a.registry, backend=a.backend, sim_th=a.sim_th)
        print(r.summary_text()); print("outputs ->", a.out)


if __name__ == "__main__":
    main()
