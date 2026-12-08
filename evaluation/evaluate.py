"""Grading for Agent 2. The ONLY place the answer key (failure episodes) is read.

Two views, both scored on the test period only (alerts and episodes that start in [split, end)):

evaluate(events, episodes, split, end)          -> per rack episode
    One episode per rack; a storm on 40 racks counts 40 times. Any-rack and same-rack numbers.
evaluate_moments(events, episodes, split, end)  -> per failure moment (main view)
    Episodes on any rack that start within MOMENT_GAP of each other are one failure moment,
    and alerts within ALERT_GAP of each other are one alert moment.

Matching window for an alert, relative to a failure that starts at S:
    [S - LEAD, S)            caught EARLY  (lead time = S - alert_time)
    [S, S + AFTER]           caught ON TIME
Some BGL episodes last for days (one rack failing nonstop), so the window is capped at S + AFTER
instead of the episode end; otherwise one long episode would make every alert look correct.

events need columns rack, alert_time. episodes need start, main_rack. All returned values are
numbers or None, so callers can average random runs.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

LEAD = timedelta(minutes=120)       # how early an alert may come and still count
AFTER = timedelta(minutes=60)       # how late an alert may come and still count as "on time"
MOMENT_GAP = timedelta(minutes=30)  # episodes starting this close together = one failure moment
ALERT_GAP = timedelta(minutes=10)   # alerts this close together = one alert moment


def _ns(s: pl.Series) -> np.ndarray:
    return s.cast(pl.Datetime("ns", "UTC")).to_numpy().astype("datetime64[ns]").astype(np.int64)


def _td(t: timedelta) -> int:
    return int(t.total_seconds() * 1e9)


def _window(split, end):
    return int(pl.Series([split]).cast(pl.Datetime("ns", "UTC")).to_numpy().astype("datetime64[ns]").astype(np.int64)[0]), \
           int(pl.Series([end]).cast(pl.Datetime("ns", "UTC")).to_numpy().astype("datetime64[ns]").astype(np.int64)[0])


def _days(lo: int, hi: int) -> float:
    return max((hi - lo) / 86400e9, 1.0)


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def _match(alert_t: np.ndarray, fail_t: np.ndarray, same: np.ndarray | None = None):
    """Boolean matrices [alert, failure]: early, on_time (optionally restricted to same rack)."""
    d = fail_t[None, :] - alert_t[:, None]              # > 0 means the alert came before the failure
    early = (d > 0) & (d <= _td(LEAD))
    on_time = (d <= 0) & (-d <= _td(AFTER))
    if same is not None:
        early &= same
        on_time &= same
    return early, on_time, d


def _summary(early, on_time, d, n_alerts, n_fail, days) -> dict:
    hit = early | on_time
    caught_early = early.any(axis=0)
    caught = hit.any(axis=0)
    leads = [d[early[:, j], j].max() / 60e9 for j in np.nonzero(caught_early)[0]]
    related = hit.any(axis=1)
    return {
        "recall_early": _r(caught_early.mean()) if n_fail else None,
        "recall": _r(caught.mean()) if n_fail else None,
        "precision": _r(related.mean()) if n_alerts else None,
        "median_lead_min": _r(np.median(leads), 1) if leads else None,
        "false_alarms_per_day": _r((~related).sum() / days, 2) if n_alerts else None,
    }


def evaluate(events: pl.DataFrame, episodes: pl.DataFrame, split, end) -> dict:
    lo, hi = _window(split, end)
    at = _ns(events["alert_time"]) if events.height else np.zeros(0, np.int64)
    keep = (at >= lo) & (at < hi)
    at, racks = at[keep], np.asarray(events["rack"].to_list(), dtype=object)[keep] if events.height else np.zeros(0, object)
    st = _ns(episodes["start"])
    ek = (st >= lo) & (st < hi)
    st, er = st[ek], np.asarray(episodes["main_rack"].to_list(), dtype=object)[ek]
    days = _days(lo, hi)

    out = {"events_test": int(len(at)), "episodes_test": int(len(st))}
    e, o, d = _match(at, st)
    for k, v in _summary(e, o, d, len(at), len(st), days).items():
        out[f"{k}_any_rack"] = v
    known = er != "UNKNOWN"                              # UNKNOWN episodes can't be matched by rack
    same = racks[:, None] == er[None, known]
    e, o, d = _match(at, st[known], same)
    for k, v in _summary(e, o, d, len(at), int(known.sum()), days).items():
        out[f"{k}_same_rack"] = v
    out["episodes_test_unknown_rack"] = int((~known).sum())
    return out


def _cluster_starts(t: np.ndarray, gap: timedelta) -> np.ndarray:
    """Chain times that are within `gap` of the previous one; return each cluster's first time."""
    if not len(t):
        return t
    t = np.sort(t)
    new = np.r_[True, np.diff(t) > _td(gap)]
    return t[new]


def evaluate_moments(events: pl.DataFrame, episodes: pl.DataFrame, split, end) -> dict:
    lo, hi = _window(split, end)
    at = _ns(events["alert_time"]) if events.height else np.zeros(0, np.int64)
    at = at[(at >= lo) & (at < hi)]
    st = _ns(episodes["start"])
    st = st[(st >= lo) & (st < hi)]
    alerts = _cluster_starts(at, ALERT_GAP)
    fails = _cluster_starts(st, MOMENT_GAP)
    e, o, d = _match(alerts, fails)
    out = {"alert_moments_test": int(len(alerts)), "failure_moments_test": int(len(fails))}
    out.update(_summary(e, o, d, len(alerts), len(fails), _days(lo, hi)))
    return out


def evaluate_windows(scored: pl.DataFrame, labels: pl.DataFrame, split, preds: dict, end=None) -> dict:
    """Anomaly detection, the standard BGL view: a rack x window is anomalous if it holds >= 1 label line.

    scored: rack, ts (+ any prediction columns). labels: rack, ts, alerts. preds: name -> boolean polars expression.
    Test period only. Also reports a random detector that flags the same number of windows among windows
    that logged anything (its precision = share of anomalous windows among active ones).
    """
    t = (scored.filter((pl.col("ts") >= split) & ((pl.col("ts") < end) if end is not None else pl.lit(True)))
         .join(labels.select("rack", pl.col("ts").cast(scored.schema["ts"]), "alerts"), on=["rack", "ts"], how="left")
         .with_columns((pl.col("alerts").fill_null(0) > 0).alias("_y")))
    y = t["_y"]
    out = {"test_windows": t.height, "anomalous_windows": int(y.sum()),
           "active_windows": int((t["total"] > 0).sum())}
    for name, expr in preds.items():
        p = t.select(expr.fill_null(False)).to_series()
        tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": _r(pr), "recall": _r(rc),
                     "f1": _r(2 * pr * rc / (pr + rc)) if pr and rc else None}
    base = out["anomalous_windows"] / max(out["active_windows"], 1)
    out["random_precision_same_count"] = _r(base)
    return out
