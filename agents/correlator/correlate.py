"""Agent 3 steps. Input = Agent 2 outputs (scores.parquet flags, anomalies.json, harmless list) + Agent 1 logs.

1. flagged windows      every flagged rack-window, INCLUDING the ones Agent 2's cooldown kept quiet
2. group                windows linked if (any rack) the next starts <= gap_min after the incident's latest end,
                        or (same rack) it starts <= same_rack_link_min after that rack's last flagged window
3. suspicious lines     error lines not on the harmless list, inside flagged windows
4. incidents            threads by template, origin (earliest line; ties -> "simultaneous"), timeline, context, evidence
"""
from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from .config import Config


def flagged_windows(scores: Path) -> pl.DataFrame:
    return (pl.read_parquet(scores, columns=["rack", "ts", "flag", "serious", "z_max", "susp_errors"])
            .filter(pl.col("flag")).drop("flag").sort("ts", "rack"))


def group(fw: pl.DataFrame, cfg: Config) -> np.ndarray:
    """Incident number for every flagged window (fw sorted by ts). Union-find over the two link rules."""
    n = fw.height
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ts = fw["ts"].to_numpy().astype("datetime64[s]").astype(np.int64)
    end = ts + cfg.window_min * 60
    gap, same = cfg.gap_min * 60, cfg.same_rack_link_min * 60
    last_on_rack: dict = {}
    run_end, run_root = -10 ** 18, -1
    for i, r in enumerate(fw["rack"].to_list()):
        if run_root >= 0 and ts[i] - run_end <= gap:           # any rack, close in time
            parent[find(i)] = find(run_root)
        j = last_on_rack.get(r)
        if j is not None and ts[i] - end[j] <= same:            # same rack, still the same problem
            parent[find(i)] = find(j)
        if ts[i] - run_end > gap:
            run_root = i
        run_end = max(run_end, end[i])
        last_on_rack[r] = i
    roots = np.array([find(i) for i in range(n)])
    # number incidents by first window time
    _, first = np.unique(roots, return_index=True)
    order = {roots[f]: k for k, f in enumerate(sorted(first))}
    return np.array([order[x] for x in roots])


def node_type(col: str = "node") -> pl.Expr:
    n = pl.col(col)
    return (pl.when(n.str.contains("-I:J")).then(pl.lit("io_node"))
            .when(n.str.contains("-C:J")).then(pl.lit("compute_node"))
            .when(n.str.contains(r"-L\d")).then(pl.lit("link_card"))
            .when(n.str.contains(r"-S")).then(pl.lit("service_card"))
            .when(n.str.contains(r"-N[0-9A-F]$")).then(pl.lit("node_card"))
            .otherwise(pl.lit("other")))


def suspicious_lines(logs: Path, fw: pl.DataFrame, harmless: list, cfg: Config) -> pl.DataFrame:
    keys = fw.select("rack", "ts", "inc").rename({"ts": "w"})
    return (pl.scan_parquet(logs)
            .filter(pl.col("parse_ok") & pl.col("is_error") & ~pl.col("template_id").is_in(harmless))
            .select("log_id", "line_no", "ts", "rack", "midplane", "node", "component", "template_id",
                    pl.col("ts").dt.truncate(f"{cfg.window_min}m").cast(fw.schema["ts"]).alias("w"))
            .join(keys.lazy(), on=["rack", "w"], how="inner")
            .with_columns(node_type().alias("node_type"))
            .sort("ts", "line_no")
            .collect())


def _iso(t) -> str | None:
    return None if t is None else t.strftime("%Y-%m-%dT%H:%M:%SZ")


DUMP = "DUMP"
DUMP_TEXT = "register / crash dump lines (numbers only)"


def is_dump(text: str) -> bool:
    """Template with no real word (e.g. '8:01bb0800 9:00000028 ...'). Agent 1 splits these into hundreds of templates."""
    words = [w for w in (text or "").replace("<*>", " ").split()
             if not re.search(r"\d", w) and not re.fullmatch(r"[0-9a-fA-F]{8}", w)]   # drop hex / numeric tokens
    return not any(re.search(r"[A-Za-z]{2,}", w) for w in words)


def build_incidents(fw: pl.DataFrame, lines: pl.DataFrame, anomalies: list, templates: dict, cfg: Config) -> list[dict]:
    step = timedelta(minutes=cfg.window_min)
    dump_ids = [t for t, txt in templates.items() if is_dump(txt)]
    lines = lines.with_columns(pl.when(pl.col("template_id").is_in(dump_ids)).then(pl.lit(DUMP))
                               .otherwise(pl.col("template_id")).alias("thread"))
    an_by_key = {(a["service"], a["window"]["start"]): a for a in anomalies}
    lines_by_inc = {k[0]: g for k, g in lines.group_by("inc")} if lines.height else {}
    out = []
    for (inc,), w in fw.group_by("inc", maintain_order=True):
        w = w.sort("ts", "rack")
        L = lines_by_inc.get(inc, lines.clear())
        start, end = w["ts"].min(), w["ts"].max() + step
        racks = sorted(w["rack"].unique().to_list())

        # timeline: racks active and suspicious lines per window
        tl = (w.group_by("ts").agg(pl.col("rack").n_unique().alias("racks"), pl.col("susp_errors").sum().alias("lines"))
              .sort("ts"))
        peak = tl.row(int(tl["racks"].arg_max()), named=True)
        joined = w.group_by("rack").agg(pl.col("ts").min().alias("t"))["t"]          # when each rack first flagged
        tl = tl.with_columns(pl.Series("racks_so_far", [int((joined <= t).sum()) for t in tl["ts"]]))

        # origin: earliest suspicious line; other racks within origin_tie_sec -> simultaneous
        origin = {"rack": w["rack"][0], "time": _iso(start), "first_log_id": None, "simultaneous": False,
                  "tied_racks": [], "basis": "first flagged window (no suspicious line)"}
        if L.height:
            t0 = L["ts"][0]
            first_per_rack = L.group_by("rack").agg(pl.col("ts").min().alias("t"))
            tied = sorted(first_per_rack.filter((pl.col("t") - t0).dt.total_microseconds() <= cfg.origin_tie_sec * 1e6)["rack"].to_list())
            origin = {"rack": L["rack"][0] if len(tied) == 1 else None, "time": t0.isoformat(),
                      "first_log_id": L["log_id"][0], "simultaneous": len(tied) > 1, "tied_racks": tied if len(tied) > 1 else [],
                      "basis": "earliest suspicious log line"}

        # threads: one per template (all numeric dump templates = one DUMP thread), biggest first
        threads = []
        if L.height:
            th = (L.group_by("thread").agg(pl.len().alias("lines"), pl.col("rack").n_unique().alias("racks"),
                                                pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last"),
                                                pl.col("log_id").first().alias("first_log_id"),
                                                pl.col("component").mode().first().alias("component"))
                  .sort("lines", "first", descending=[True, False]))
            for r in th.head(cfg.max_threads).iter_rows(named=True):
                threads.append({"template_id": r["thread"],
                                "text": DUMP_TEXT if r["thread"] == DUMP else templates.get(r["thread"], ""),
                                "lines": r["lines"], "racks": r["racks"], "component": r["component"],
                                "first": r["first"].isoformat(), "last": r["last"].isoformat(),
                                "first_log_id": r["first_log_id"]})

        # context: only what the data has
        comp = dict(L["component"].value_counts().iter_rows()) if L.height else {}
        nt = dict(L["node_type"].value_counts().iter_rows()) if L.height else {}
        app = comp.get("APP", 0) / max(sum(comp.values()), 1)
        kind = "unknown" if not comp else ("application/job" if app >= cfg.app_share_for_job else "system/hardware")

        # anomalies of Agent 2 inside this incident + evidence
        an = [an_by_key[(r, _iso(t))] for r, t in zip(w["rack"], w["ts"]) if (r, _iso(t)) in an_by_key]
        evidence = [t["first_log_id"] for t in threads]
        for a in an:
            evidence += [x for x in a["evidence_log_ids"] if x not in evidence]
        out.append({
            "incident_id": None, "start": _iso(start), "end": _iso(end),
            "duration_min": round((end - start).total_seconds() / 60, 1),
            "level": "serious" if w["serious"].any() else "watch",
            "racks": racks, "n_racks": len(racks),
            "midplanes": sorted(L["midplane"].unique().to_list()) if L.height else [],
            "kind": kind, "components": comp, "node_types": nt,
            "origin": origin,
            "spread": {"racks_first_window": int(tl["racks"][0]), "peak_racks": int(peak["racks"]),
                       "minutes_to_peak": round((peak["ts"] - start).total_seconds() / 60, 1),
                       "minutes_until_last_rack_joined": round((joined.max() - start).total_seconds() / 60, 1)},
            "timeline": [{"t": _iso(r["ts"]), "racks": r["racks"], "racks_so_far": r["racks_so_far"], "lines": int(r["lines"])}
                         for r in tl.iter_rows(named=True)],
            "threads": threads, "n_threads": int(L["thread"].n_unique()) if L.height else 0,
            "suspicious_lines": L.height, "flagged_windows": w.height,
            "max_z": round(float(w["z_max"].max()), 2),
            "anomaly_ids": [a["anomaly_id"] for a in an],
            "evidence_log_ids": evidence[: cfg.max_evidence],
        })
    out.sort(key=lambda x: (x["start"], x["racks"]))
    for i, x in enumerate(out, 1):
        x["incident_id"] = f"INC-{i:04d}"
    return out
