"""Dense (rack x time-window) feature grid, with targets built from failure episodes.

Everything is vectorised on arrays of shape (n_racks, n_windows); window = 5 minutes by default.
Features at window t use ONLY data up to the end of window t (causal). Labels (is_alert) never
enter a feature: they are used for (1) the target y, (2) the "episode in progress" mask and
(3) evaluation.

Target  y[r,t] = an episode STARTS on rack r within the next `horizon` minutes (windows t+1..t+h).
Eligible rows (`elig`) = the model is allowed to warn:
    - no episode in progress / cooldown on that rack (we predict onsets, not ongoing failures)
    - the rack logged something in the last 60 min (we can only judge racks we can see)
    - past the burn-in period and with a full horizon inside the data
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURE_NAMES = [
    "ev15", "er15", "rare15", "new15",          # last 15 min: events, errors, rare/new templates
    "ev60", "er60", "rare60", "warn60",         # last 60 min
    "uniq", "err_ratio15", "ev24h", "since_last",
    "sys_ev15", "sys_er15", "sys_rare15", "sys_err_ratio15",   # whole-system context
    "z_err", "z_rare", "z_ev", "z_err_run", "z_rare_run",      # robust z vs rack's own previous 24h
]


@dataclass
class Grid:
    freq_min: int
    horizon_w: int
    cooldown_w: int
    burn_in_w: int
    t0: float
    n_win: int
    racks: List[str]
    train_end_t: int
    feats: Dict[str, np.ndarray]
    counts: Dict[str, np.ndarray]
    y: np.ndarray
    elig: np.ndarray
    active: np.ndarray
    load_spike: np.ndarray
    start_cum: np.ndarray
    elig_cum: np.ndarray
    ep_rack: np.ndarray
    ep_ws: np.ndarray
    ep_start_epoch: np.ndarray
    ep_ids: List[str]

    @property
    def step(self) -> int:
        return self.freq_min * 60

    def window_start_epoch(self, t: int) -> float:
        return self.t0 + t * self.step


def _rsum(a: np.ndarray, k: int) -> np.ndarray:
    """Sum of the last k windows INCLUDING the current one."""
    c = np.cumsum(a, axis=1, dtype=np.float64)
    out = c.copy()
    if k < a.shape[1]:
        out[:, k:] -= c[:, :-k]
    return out.astype(np.float32)


def robust_z(a: np.ndarray, k: int = 288, min_periods: int = 24, floor: float = 1.0) -> np.ndarray:
    """(x - rolling median) / robust sigma of the PREVIOUS k windows (current excluded).

    robust sigma = IQR / 1.349 (same role as MAD, vectorised), floored so that sparse counts
    (median 0, IQR 0) do not make a single event look infinitely abnormal.
    """
    df = pd.DataFrame(a.T.astype(np.float64))
    roll = df.rolling(k, min_periods=min_periods)
    med = roll.quantile(0.5).shift(1)
    q1 = roll.quantile(0.25).shift(1)
    q3 = roll.quantile(0.75).shift(1)
    sigma = ((q3 - q1) / 1.349).clip(lower=floor)
    return ((df - med) / sigma).fillna(0.0).to_numpy().T.astype(np.float32)


def build_grid(table: pd.DataFrame, episodes: pd.DataFrame, freq_min: int = 5, horizon_min: int = 60,
               cooldown_min: int = 30, train_frac: float = 0.7, train_end_t: int | None = None,
               rare_thresh: float = 1e-4, burn_in_min: int = 360, robust: bool = True,
               rare_mode: str = "rolling") -> Grid:
    ok = table[table["parse_ok"] & table["ts_epoch"].notna()].reset_index(drop=True)
    if ok.empty:
        raise ValueError("no parsable rows with timestamps")
    step = freq_min * 60
    ts = ok["ts_epoch"].to_numpy()
    t0 = float(np.floor(ts.min() / step) * step)
    T = int((ts.max() - t0) // step) + 1
    if train_end_t is None:
        train_end_t = int(T * train_frac)
    racks = sorted(ok["rack"].unique().tolist())
    R = len(racks)
    rcode = pd.Categorical(ok["rack"], categories=racks).codes.astype(np.int64)
    w = ((ts - t0) // step).astype(np.int64)
    flat = rcode * T + w
    size = R * T

    def count(mask=None) -> np.ndarray:
        f = flat if mask is None else flat[mask]
        return np.bincount(f, minlength=size).reshape(R, T).astype(np.float32)

    tid = pd.Categorical(ok["tid"])
    if rare_mode == "rolling":
        # --- rarity from the PAST only, recomputed as time goes on: a line is rare when its template
        # made up < rare_thresh of all lines seen before it. (The old "train" mode froze the common set
        # at the end of training, so every template first seen in the test period stayed "rare" forever
        # and the rare-template features drifted upward in the test period.)
        order = np.argsort(ts, kind="stable")
        codes = tid.codes[order]
        seen = pd.Series(codes).groupby(codes).cumcount().to_numpy()
        is_rare = np.empty(len(ok), dtype=bool)
        is_rare[order] = seen < rare_thresh * np.arange(1, len(codes) + 1)
    else:
        # --- old: rarity defined on the TRAIN period only
        train_end_epoch = t0 + train_end_t * step
        train_freq = pd.Series(tid[ts < train_end_epoch]).value_counts(normalize=True)
        common = set(train_freq[train_freq >= rare_thresh].index)
        is_rare = ~pd.Series(tid).isin(common).to_numpy()
    # --- novelty: the first occurrence of each template in the whole timeline
    order_first = pd.DataFrame({"c": tid.codes, "t": ts}).groupby("c")["t"].idxmin().to_numpy()
    is_new = np.zeros(len(ok), dtype=bool)
    is_new[order_first] = True
    uniq_pairs = pd.DataFrame({"f": flat, "c": tid.codes}).drop_duplicates()

    c = {
        "ev": count(),
        "err": count(ok["is_error"].to_numpy()),
        "warn": count((ok["severity"] == "WARNING").to_numpy()),
        "rare": count(is_rare),
        "new": count(is_new),
        "alert": count(ok["is_alert"].to_numpy()),
        "uniq": np.bincount(uniq_pairs["f"].to_numpy(), minlength=size).reshape(R, T).astype(np.float32),
    }

    f: Dict[str, np.ndarray] = {}
    f["ev15"], f["er15"], f["rare15"], f["new15"] = (_rsum(c[k], 3) for k in ("ev", "err", "rare", "new"))
    f["ev60"], f["er60"], f["rare60"], f["warn60"] = (_rsum(c[k], 12) for k in ("ev", "err", "rare", "warn"))
    f["uniq"] = c["uniq"]
    f["err_ratio15"] = f["er15"] / np.maximum(f["ev15"], 1.0)
    f["ev24h"] = _rsum(c["ev"], 288)
    idx = np.arange(T)[None, :]
    last = np.maximum.accumulate(np.where(c["ev"] > 0, idx, -1), axis=1)
    f["since_last"] = np.where(last >= 0, idx - last, 288).clip(max=288).astype(np.float32)
    for name, src in (("sys_ev15", "ev15"), ("sys_er15", "er15"), ("sys_rare15", "rare15")):
        f[name] = np.repeat(f[src].sum(axis=0, keepdims=True), R, axis=0)
    f["sys_err_ratio15"] = f["sys_er15"] / np.maximum(f["sys_ev15"], 1.0)

    if robust:
        f["z_err"] = robust_z(c["err"])
        f["z_rare"] = robust_z(c["rare"])
        f["z_ev"] = robust_z(c["ev"])
    else:
        f["z_err"] = f["z_rare"] = f["z_ev"] = np.zeros((R, T), np.float32)
    for src, dst in (("z_err", "z_err_run"), ("z_rare", "z_rare_run")):
        run = np.zeros((R, T), np.float32)
        run[:, 1:] = np.minimum(f[src][:, 1:], f[src][:, :-1])  # high for 2 consecutive windows
        f[dst] = run
    # traffic spike: volume is abnormal but errors and novelty are not -> suppress, keep in a list
    load_spike = (f["z_ev"] > 4) & (f["z_err"] <= 2) & (f["z_rare"] <= 2)

    # --- targets from episodes (labels used ONLY here and for evaluation)
    h = max(1, horizon_min // freq_min)
    cd = max(0, cooldown_min // freq_min)
    rack_index = {r: i for i, r in enumerate(racks)}
    ep = episodes[episodes["rack"].isin(rack_index)].copy() if len(episodes) else episodes
    ep_rack = ep["rack"].map(rack_index).to_numpy(dtype=np.int64) if len(ep) else np.zeros(0, np.int64)
    ep_ws = ((ep["start_epoch"].to_numpy() - t0) // step).astype(np.int64) if len(ep) else np.zeros(0, np.int64)
    ep_we = ((ep["end_epoch"].to_numpy() - t0) // step).astype(np.int64) if len(ep) else np.zeros(0, np.int64)
    ep_start = ep["start_epoch"].to_numpy() if len(ep) else np.zeros(0)
    keep = (ep_ws >= 0) & (ep_ws < T)
    ep_rack, ep_ws, ep_we, ep_start = ep_rack[keep], ep_ws[keep], ep_we[keep], ep_start[keep]
    ep_ids = ep["episode_id"].to_numpy()[keep].tolist() if len(ep) else []

    start_ind = np.zeros((R, T), np.int32)
    start_ind[ep_rack, ep_ws] = 1
    start_cum = np.cumsum(start_ind, axis=1, dtype=np.int32)
    hi = np.minimum(np.arange(T) + h, T - 1)
    y = (start_cum[:, hi] - start_cum) > 0

    diff = np.zeros((R, T + 1), np.int32)
    np.add.at(diff, (ep_rack, ep_ws), 1)
    np.add.at(diff, (ep_rack, np.minimum(ep_we + cd, T - 1) + 1), -1)
    active = (np.cumsum(diff, axis=1)[:, :T] > 0) | (c["alert"] > 0)

    burn = max(1, burn_in_min // freq_min)
    elig = (~active) & (f["ev60"] > 0) & (idx >= burn) & (idx < T - h)
    elig_cum = np.cumsum(elig, axis=1, dtype=np.int32)

    log.info("grid: %d racks x %d windows, %d eligible cells (%.1f%%), %d positives, %d episodes",
             R, T, int(elig.sum()), 100 * elig.mean(), int((y & elig).sum()), len(ep_ids))
    return Grid(freq_min, h, cd, burn, t0, T, racks, int(train_end_t), f, c, y, elig, active, load_spike,
                start_cum, elig_cum, ep_rack, ep_ws, ep_start, ep_ids)


def stack(feats: Dict[str, np.ndarray], mask: np.ndarray, names: List[str] = FEATURE_NAMES) -> np.ndarray:
    return np.column_stack([feats[n][mask] for n in names]).astype(np.float32)
