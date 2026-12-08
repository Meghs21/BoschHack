"""Day-1 early-warning detector: robust z-score per rack + load-spike suppression.

score[r,t] = max(z_err_run, z_rare_run) where z_* compares the window with the same rack's previous
24 h (rolling median, IQR-based robust sigma, floored) and *_run requires 2 consecutive high windows.
A window flagged as a LOAD SPIKE (volume z > 4 but errors and rare templates normal) scores 0: the
alert is suppressed and the spike is kept in a separate list (scenario "normal spike vs real anomaly").
No labels are used anywhere in here.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from model.features import Grid

SIGNALS = {"z_err_run": "error count", "z_rare_run": "rare/new templates"}


def detector_score(grid: Grid, suppress_load_spikes: bool = True) -> np.ndarray:
    s = np.maximum(grid.feats["z_err_run"], grid.feats["z_rare_run"]).astype(np.float32)
    if suppress_load_spikes:
        s = np.where(grid.load_spike, 0.0, s).astype(np.float32)
    return s


def _merge(rr: np.ndarray, tt: np.ndarray, gap_w: int) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for r, t in zip(rr.tolist(), tt.tolist()):
        if out and out[-1][0] == r and t - out[-1][2] <= gap_w:
            out[-1] = (r, out[-1][1], t)
        else:
            out.append((r, t, t))
    return out


def extract_anomalies(grid: Grid, thr: float = 4.0, merge_min: int = 15) -> Tuple[List[Dict], List[Dict]]:
    """Flagged windows merged into anomalies; plus the list of suppressed load spikes."""
    gap_w = max(1, merge_min // grid.freq_min)
    score = detector_score(grid, True)
    flagged = (score >= thr) & (grid.elig | grid.active)
    anomalies = []
    for i, (r, a, b) in enumerate(_merge(*np.nonzero(flagged), gap_w), 1):
        sl = (r, slice(a, b + 1))
        peaks = {k: float(grid.feats[k][sl].max()) for k in SIGNALS}
        nxt = grid.ep_ws[(grid.ep_rack == r) & (grid.ep_ws > b) & (grid.ep_ws <= b + grid.horizon_w)]
        lead = None
        if len(nxt):
            idx = np.where((grid.ep_rack == r) & (grid.ep_ws == nxt.min()))[0][0]
            lead = round((grid.ep_start_epoch[idx] - (grid.window_start_epoch(a))) / 60.0, 1)
        anomalies.append({
            "anomaly_id": f"AN-{i:05d}", "rack": grid.racks[r], "t_start": int(a), "t_end": int(b),
            "start": pd.Timestamp(grid.window_start_epoch(a), unit="s", tz="UTC").isoformat(),
            "end": pd.Timestamp(grid.window_start_epoch(b + 1), unit="s", tz="UTC").isoformat(),
            "peak_score": round(float(score[sl].max()), 2),
            "main_signal": SIGNALS[max(peaks, key=peaks.get)],
            "signals": {SIGNALS[k]: round(v, 2) for k, v in peaks.items()},
            "during_failure_episode": bool(grid.active[sl].any()),
            "followed_by_episode_in_min": lead,  # evaluation info only
        })
    spikes = []
    sp = grid.load_spike & ~(score >= thr)
    for i, (r, a, b) in enumerate(_merge(*np.nonzero(sp), gap_w), 1):
        spikes.append({
            "spike_id": f"SP-{i:05d}", "rack": grid.racks[r],
            "start": pd.Timestamp(grid.window_start_epoch(a), unit="s", tz="UTC").isoformat(),
            "end": pd.Timestamp(grid.window_start_epoch(b + 1), unit="s", tz="UTC").isoformat(),
            "peak_volume_z": round(float(grid.feats["z_ev"][r, a:b + 1].max()), 2),
            "events": int(grid.counts["ev"][r, a:b + 1].sum()),
            "errors": int(grid.counts["err"][r, a:b + 1].sum()),
            "followed_by_episode": bool(((grid.ep_rack == r) & (grid.ep_ws > b) & (grid.ep_ws <= b + grid.horizon_w)).any()),
        })
    return anomalies, spikes


def attach_evidence(anomalies: List[Dict], table: pd.DataFrame, grid: Grid, n: int = 3) -> None:
    """Add up to n evidence log ids per anomaly (errors first, then rare templates). In place."""
    ok = table[table["parse_ok"] & table["ts_epoch"].notna()]
    ok = ok.sort_values(["rack", "ts_epoch"], kind="stable")
    rack_arr = ok["rack"].to_numpy()
    ts_arr = ok["ts_epoch"].to_numpy()
    bounds = {r: (np.searchsorted(rack_arr, r, "left"), np.searchsorted(rack_arr, r, "right"))
              for r in set(a["rack"] for a in anomalies)}
    tid_freq = ok["tid"].value_counts()
    for a in anomalies:
        lo, hi = bounds[a["rack"]]
        t_lo = grid.window_start_epoch(a["t_start"])
        t_hi = grid.window_start_epoch(a["t_end"] + 1)
        i0 = lo + np.searchsorted(ts_arr[lo:hi], t_lo, "left")
        i1 = lo + np.searchsorted(ts_arr[lo:hi], t_hi, "left")
        win = ok.iloc[i0:i1]
        if win.empty:
            a["evidence"] = []
            continue
        rarity = win["tid"].map(lambda t: 1.0 / max(int(tid_freq.get(t, 1)), 1)).astype(float)
        score = win["is_error"].astype(float) * 2 + rarity.rank(pct=True)
        pick = win.assign(_s=score.to_numpy()).sort_values(["_s", "ts_epoch"], ascending=[False, True]).head(n)
        a["evidence"] = [{"log_id": f"L-{int(r.line_no)}", "line_no": int(r.line_no), "node": r.node,
                          "severity": r.severity, "event_id": r.tid} for r in pick.itertuples()]
