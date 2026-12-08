"""Episode-level evaluation of any per-(rack, window) score.

An ALERT is raised on a rack when score >= threshold; after an alert that rack is silenced for one
horizon (debouncing). Then:
  precision     = alerts followed by an episode START on that rack within the horizon / all alerts
  recall        = episodes that had >= 1 alert in the horizon BEFORE their start / episodes
  lead time     = episode start - end of the first such alert window
  false alarms  = alerts not followed by an episode, per day
Episodes whose rack logged nothing in the horizon before the start are "not scorable" (no row to warn
from). Recall is reported both over all episodes and over scorable ones.
`row_base_rate` is the share of eligible rows with an episode ahead: a precision near it is no better
than chance, so `precision_lift = precision / row_base_rate` is reported as well.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from model.features import Grid


def alerts_from_scores(S: np.ndarray, grid: Grid, thr: float, t_lo: int, t_hi: int) -> Tuple[np.ndarray, np.ndarray]:
    mask = grid.elig & (S >= thr)
    mask[:, :t_lo] = False
    mask[:, t_hi:] = False
    rr, tt = np.nonzero(mask)  # row-major: rack, then time
    keep_r, keep_t = [], []
    last_r, last_t = -1, -10 ** 9
    for r, t in zip(rr.tolist(), tt.tolist()):
        if r != last_r or t - last_t >= grid.horizon_w:
            keep_r.append(r)
            keep_t.append(t)
            last_r, last_t = r, t
    return np.array(keep_r, dtype=np.int64), np.array(keep_t, dtype=np.int64)


def evaluate_scores(S: np.ndarray, grid: Grid, thr: float, t_lo: int, t_hi: int) -> Dict:
    h, T = grid.horizon_w, grid.n_win
    ar, at = alerts_from_scores(S, grid, thr, t_lo, t_hi)
    hi = np.minimum(at + h, T - 1)
    tp_flags = (grid.start_cum[ar, hi] - grid.start_cum[ar, at]) > 0 if len(ar) else np.zeros(0, bool)

    by_rack: Dict[int, np.ndarray] = {}
    for r in np.unique(ar):
        by_rack[int(r)] = at[ar == r]  # already sorted by t

    in_period = (grid.ep_ws >= t_lo) & (grid.ep_ws < t_hi)
    leads, detected, scorable = [], 0, 0
    n_eps = int(in_period.sum())
    for r, ws, start in zip(grid.ep_rack[in_period], grid.ep_ws[in_period], grid.ep_start_epoch[in_period]):
        a, b = max(ws - h, 0), ws - 1
        can_score = b >= a and (grid.elig_cum[r, b] - (grid.elig_cum[r, a - 1] if a > 0 else 0)) > 0
        scorable += int(can_score)
        arr = by_rack.get(int(r))
        if arr is None:
            continue
        lo, hi_i = np.searchsorted(arr, ws - h, "left"), np.searchsorted(arr, ws, "left")
        if hi_i > lo:
            detected += 1
            alert_end = grid.t0 + (arr[lo] + 1) * grid.step
            leads.append(max(0.0, (start - alert_end) / 60.0))

    n_alerts = int(len(ar))
    tp = int(tp_flags.sum())
    precision = tp / n_alerts if n_alerts else 0.0
    recall_all = detected / n_eps if n_eps else 0.0
    recall_scorable = detected / scorable if scorable else 0.0
    f1 = 2 * precision * recall_scorable / (precision + recall_scorable) if precision + recall_scorable else 0.0
    days = max((t_hi - t_lo) * grid.step / 86400.0, 1e-9)
    period = grid.elig.copy()
    period[:, :t_lo] = False
    period[:, t_hi:] = False
    base = float(grid.y[period].mean()) if period.any() else 0.0
    return {
        "threshold": float(thr), "n_episodes": n_eps, "n_scorable_episodes": int(scorable),
        "episodes_detected": int(detected), "recall_all": round(recall_all, 4),
        "recall_scorable": round(recall_scorable, 4), "n_alerts": n_alerts, "true_alerts": tp,
        "precision": round(precision, 4), "f1": round(f1, 4),
        "false_alarms_per_day": round((n_alerts - tp) / days, 3),
        "median_lead_min": round(float(np.median(leads)), 1) if leads else None,
        "mean_lead_min": round(float(np.mean(leads)), 1) if leads else None,
        "row_base_rate": round(base, 5),
        "precision_lift": round(precision / base, 2) if base > 0 else None,
        "days": round(days, 2),
    }


def pick_threshold(S: np.ndarray, grid: Grid, t_lo: int, t_hi: int, candidates: Iterable[float],
                   fa_budget: float = 3.0) -> Tuple[float, Dict]:
    """Best episode-level F1 on the validation period among thresholds whose false alarms/day <= fa_budget.

    If no candidate fits the budget, the one with the fewest false alarms wins. Ties -> higher threshold.
    """
    results = [(thr, evaluate_scores(S, grid, thr, t_lo, t_hi)) for thr in sorted(set(float(c) for c in candidates))]
    ok = [(t, m) for t, m in results if m["false_alarms_per_day"] <= fa_budget]
    if ok:
        thr, m = max(ok, key=lambda tm: (tm[1]["f1"], tm[0]))
    else:
        thr, m = min(results, key=lambda tm: (tm[1]["false_alarms_per_day"], -tm[0]))
    return thr, m


def alerts_frame(S: np.ndarray, grid: Grid, thr: float, t_lo: int, t_hi: int) -> pd.DataFrame:
    ar, at = alerts_from_scores(S, grid, thr, t_lo, t_hi)
    if not len(ar):
        return pd.DataFrame(columns=["rack", "t", "window_end", "score", "followed_by_episode", "lead_min"])
    hi = np.minimum(at + grid.horizon_w, grid.n_win - 1)
    tp = (grid.start_cum[ar, hi] - grid.start_cum[ar, at]) > 0
    lead = np.full(len(ar), np.nan)
    for i, (r, t) in enumerate(zip(ar, at)):
        if tp[i]:
            nxt = grid.ep_ws[(grid.ep_rack == r) & (grid.ep_ws > t) & (grid.ep_ws <= t + grid.horizon_w)]
            if len(nxt):
                idx = np.where((grid.ep_rack == r) & (grid.ep_ws == nxt.min()))[0][0]
                lead[i] = (grid.ep_start_epoch[idx] - (grid.t0 + (t + 1) * grid.step)) / 60.0
    return pd.DataFrame({
        "rack": [grid.racks[r] for r in ar], "t": at,
        "window_end": pd.to_datetime(grid.t0 + (at + 1) * grid.step, unit="s", utc=True),
        "score": S[ar, at], "followed_by_episode": tp, "lead_min": np.round(lead, 1),
    })
