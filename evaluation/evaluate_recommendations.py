"""Grade Agent 5 against BGL's alert tags (scoring only; Agent 5 never reads labels).

    python -m evaluation.evaluate_recommendations  -> data/outputs/recommendation_scorecard.json

TAG_CATEGORY maps each of BGL's 41 alert tags to a playbook category, by hand, from the tag's meaning (Oliner & Stearley's
BGL categories: KERN* kernel, APP* application/ciod, LINK* link cards, MAS* / MON* service node). For an incident, the label lines
on its racks during it give: the FIRST failure's category, the MAJORITY category, and the SET of categories.
Measured: coverage (a known cause category), main category == first labelled failure, == majority, in the set, and how many of
the labelled categories the recommendation names at all (main + also seen). The main-category rule (earliest vs most lines)
is chosen on TRAINING incidents; dev-test is reported for both. The hold-out is not touched.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

import polars as pl

from agents.recommender.playbook import CAUSES
from agents.recommender.recommend import main_category
from evaluation.early_warnings import split_time

TAG_CATEGORY = {
    **{t: "memory_cpu" for t in ("KERNDTLB", "KERNSTOR", "KERNMC", "KERNTLBE", "KERNBIT", "KERNPROG", "KERNFLOAT", "MMCS")},
    **{t: "io_node_comm" for t in ("APPSEV", "APPREAD", "APPRES", "APPTO")},
    **{t: "filesystem" for t in ("KERNMNTF", "KERNMNT", "APPOUT")},
    **{t: "job_abort" for t in ("KERNTERM", "KERNRTSP", "KERNRTSA")},
    **{t: "interconnect" for t in ("KERNREC", "KERNEXT", "APPTORUS")},
    **{t: "job_config" for t in ("APPUNAV", "APPBUSY", "APPCHILD", "APPALLOC")},
    **{t: "control_network" for t in ("KERNMICRO", "KERNSOCK", "KERNCON", "LINKIAP", "LINKPAP", "LINKDISC", "LINKBLL",
                                      "MASABNORM", "MASNORM", "MONNULL", "MONILL")},
    **{t: "power_thermal" for t in ("KERNPOW", "KERNSERV", "MONPOW")},
    "KERNPAN": "kernel_crash", "KERNNOETH": "ethernet",
}


def _t(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def label_view(incidents: list, logs: Path) -> dict:
    """{incident_id: {"first": cat, "majority": cat, "set": [...]}} for incidents with label lines on their racks during them."""
    lab = (pl.scan_parquet(logs).filter(pl.col("label") != "-").select("ts", "rack", "label", "line_no").collect()
           .with_columns(pl.col("label").replace_strict(TAG_CATEGORY, default="unmapped").alias("cat")).sort("line_no"))
    out = {}
    for x in incidents:
        m = lab.filter(pl.col("rack").is_in(x["racks"]) & pl.col("ts").is_between(_t(x["start"]), _t(x["end"])))
        if m.height:
            c = Counter(m["cat"].to_list())
            out[x["incident_id"]] = {"first": m["cat"][0], "majority": c.most_common(1)[0][0], "set": sorted(c), "lines": m.height}
    return out


def grade(incidents: list, recs: dict, labels: dict, rule: str | None = None) -> dict:
    rows = []
    for x in incidents:
        r = recs[x["incident_id"]]
        if rule is None:
            main, also = r["category"], [a["category"] for a in r["also_seen"]]
        else:
            cat, _, others = main_category(x["threads"], rule)
            main, also = cat["id"], list(others)
        rows.append((x["incident_id"], main, also, labels.get(x["incident_id"])))
    lab = [(m, a, l) for _, m, a, l in rows if l]
    n = len(lab)
    f = lambda k: round(sum(k(m, a, l) for m, a, l in lab) / n, 3) if n else None
    return {"incidents": len(rows), "with_label_lines": n,
            "coverage_known_cause": round(sum(m in CAUSES for _, m, _, _ in rows) / max(len(rows), 1), 3),
            "main_eq_first_failure": f(lambda m, a, l: m == l["first"]),
            "main_eq_majority": f(lambda m, a, l: m == l["majority"]),
            "main_in_labelled_set": f(lambda m, a, l: m in l["set"]),
            "labelled_categories_named": round(sum(len(set(l["set"]) & ({m} | set(a))) for m, a, l in lab)
                                               / max(sum(len(l["set"]) for _, _, l in lab), 1), 3),
            "_rows": [(i, m, l["first"] if l else None) for i, m, _, l in rows]}


def bootstrap(rows: list, reps: int = 1000, seed: int = 7) -> list:
    pairs = [(m == f) for _, m, f in rows if f]
    if not pairs:
        return [None, None]
    rnd = random.Random(seed)
    vals = sorted(sum(rnd.choice(pairs) for _ in pairs) / len(pairs) for _ in range(reps))
    return [round(vals[int(0.025 * reps)], 3), round(vals[int(0.975 * reps)], 3)]


def score_period(lo, hi, out: Path = Path("data/outputs"), logs: Path = Path("data/processed/logs.parquet")) -> dict:
    """Agent 5 graded on incidents starting in [lo, hi) (used by the sealed hold-out scorer)."""
    split, _ = split_time()
    incidents = json.loads((out / "incidents.json").read_text(encoding="utf-8"))
    recs = {r["incident_id"]: r for r in json.loads((out / "recommendations.json").read_text(encoding="utf-8"))}
    train = [x for x in incidents if _t(x["start"]) < split]
    xs = [x for x in incidents if lo <= _t(x["start"]) < hi]
    labels = label_view(train + xs, logs)
    majority = Counter(labels[x["incident_id"]]["first"] for x in train if x["incident_id"] in labels).most_common(1)[0][0]
    g = grade(xs, recs, labels)
    rows = g.pop("_rows")
    lab = [(m, f) for _, m, f in rows if f]
    return g | {"main_eq_first_95ci": bootstrap(rows), "train_majority_category": majority,
                "baseline_majority_category": round(sum(f == majority for _, f in lab) / max(len(lab), 1), 3)}


def main(out: Path = Path("data/outputs"), logs: Path = Path("data/processed/logs.parquet")) -> dict:
    split, end = split_time()
    incidents = json.loads((out / "incidents.json").read_text(encoding="utf-8"))
    recs = {r["incident_id"]: r for r in json.loads((out / "recommendations.json").read_text(encoding="utf-8"))}
    train = [x for x in incidents if _t(x["start"]) < split]
    dev = [x for x in incidents if split <= _t(x["start"]) < end]
    labels = label_view(train + dev, logs)

    choice = {rule: grade(train, recs, labels, rule)["main_eq_first_failure"] for rule in ("earliest", "most_lines")}
    majority = Counter(labels[x["incident_id"]]["first"] for x in train if x["incident_id"] in labels).most_common(1)[0][0]
    res = {"split": str(split), "dev_end": str(end), "rule_choice_on_training": choice,
           "train_majority_category": majority, "tag_category": TAG_CATEGORY}
    for name, xs in (("train", train), ("dev", dev)):
        g = grade(xs, recs, labels)
        rows = g.pop("_rows")
        alt = grade(xs, recs, labels, "most_lines")
        alt.pop("_rows")
        lab = [(m, f) for _, m, f in rows if f]
        res[name] = g | {"main_eq_first_95ci": bootstrap(rows),
                         "baseline_majority_category": round(sum(f == majority for _, f in lab) / max(len(lab), 1), 3),
                         "alt_rule_most_lines": {k: alt[k] for k in ("main_eq_first_failure", "main_eq_majority", "main_in_labelled_set")},
                         "categories": dict(Counter(m for _, m, _ in rows).most_common()),
                         "confusion_main_vs_first": {f"{m} -> {f}": c for (m, f), c in Counter(lab).most_common() if m != f}}
    (out / "recommendation_scorecard.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "tag_category"}, indent=1))
