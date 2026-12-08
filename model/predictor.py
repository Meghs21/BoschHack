"""Failure predictor: gradient boosting that scores P(failure episode starts on this rack within the horizon).

Time-ordered protocol (no shuffling, no peeking):
    |---- fit (first 80% of train period) ----|gap|-- val (threshold chosen here) --|gap|---- TEST (last 30%) ----|
The `gap` is one horizon, so no training label looks into the next period.
Baselines are evaluated with the same protocol and the same alert/episode metrics:
    naive   : alert when the rack's errors in the last 15 min >= k   (k tuned on val)
    robust_z: the Day-1 detector with the fixed rule z > 4 for 2 windows (no tuning)
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from model.detector import detector_score
from model.evaluate import evaluate_scores, pick_threshold
from model.features import FEATURE_NAMES, Grid, stack

log = logging.getLogger(__name__)
QUANTILES = [0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995]
# +1 = the predicted risk may only go UP when this feature goes up
MONOTONIC = {"er15": 1, "rare15": 1, "new15": 1, "er60": 1, "rare60": 1, "warn60": 1, "err_ratio15": 1,
             "z_err": 1, "z_rare": 1, "z_err_run": 1, "z_rare_run": 1}


def _fill(S: np.ndarray, mask: np.ndarray, values: np.ndarray) -> None:
    S[mask] = values


def split_masks(grid: Grid, val_frac: float = 0.2) -> Dict[str, np.ndarray]:
    T, h = grid.n_win, grid.horizon_w
    t = np.arange(T)[None, :]
    train_hi = grid.train_end_t - h
    fit_end = grid.burn_in_w + int((train_hi - grid.burn_in_w) * (1 - val_frac))
    return {
        "fit": grid.elig & (t < fit_end),
        "val": grid.elig & (t >= fit_end + h) & (t < train_hi),
        "test": grid.elig & (t >= grid.train_end_t),
        "bounds": {"fit_end": fit_end, "val_lo": fit_end + h, "val_hi": train_hi,
                   "test_lo": grid.train_end_t, "test_hi": T - h},
    }


def train_predictor(grid: Grid, seed: int = 0, max_train_rows: int = 1_500_000, max_iter: int = 300,
                    fa_budget: float = 3.0) -> Dict:
    rng = np.random.default_rng(seed)
    m = split_masks(grid)
    b = m["bounds"]
    X_fit, y_fit = stack(grid.feats, m["fit"]), grid.y[m["fit"]].astype(int)
    n_pos = int(y_fit.sum())
    if n_pos == 0:
        raise ValueError("No positive training rows (no episode starts in the fit period). "
                         "Use more data, a longer horizon, or check the episode settings.")

    w = np.ones(len(y_fit), np.float64)
    neg = np.flatnonzero(y_fit == 0)
    if len(y_fit) > max_train_rows:  # keep all positives, subsample negatives (re-weighted)
        keep_neg = rng.choice(neg, size=max(max_train_rows - n_pos, 1), replace=False)
        w[keep_neg] = len(neg) / len(keep_neg)
        sel = np.sort(np.concatenate([np.flatnonzero(y_fit == 1), keep_neg]))
        X_fit, y_fit, w = X_fit[sel], y_fit[sel], w[sel]
    neg_weight = w[y_fit == 0].sum()
    w[y_fit == 1] = min(30.0, max(1.0, neg_weight / n_pos))

    def make(n_iter: int) -> HistGradientBoostingClassifier:
        # Small trees + strong regularisation: positives are rare, so big models memorise the past.
        # Monotonic constraints encode domain knowledge: more errors / rarer templates never LOWER the risk.
        return HistGradientBoostingClassifier(
            max_iter=n_iter, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=5.0, monotonic_cst=[MONOTONIC.get(n, 0) for n in FEATURE_NAMES],
            early_stopping=False, random_state=seed)

    clf = make(max_iter)
    clf.fit(X_fit, y_fit, sample_weight=w)

    # number of boosting rounds chosen on the VALIDATION period (time-ordered, never on test)
    Xv_all, yv_all = stack(grid.feats, m["val"]), grid.y[m["val"]].astype(int)
    n_best = 100
    if 0 < yv_all.sum() < len(yv_all):
        best_ap = -1.0
        for i, proba in enumerate(clf.staged_predict_proba(Xv_all), 1):
            if i % 10 == 0 or i == max_iter:
                ap = average_precision_score(yv_all, proba[:, 1])
                if ap > best_ap + 1e-6:
                    best_ap, n_best = ap, i
    if n_best != max_iter:
        clf = make(n_best)
        clf.fit(X_fit, y_fit, sample_weight=w)
    log.info("boosting rounds chosen on validation: %d", n_best)

    S = np.full(grid.elig.shape, np.nan, np.float32)
    for part in ("val", "test"):
        if m[part].any():
            _fill(S, m[part], clf.predict_proba(stack(grid.feats, m[part]))[:, 1].astype(np.float32))

    # ---- row-level diagnostics (test)
    y_test = grid.y[m["test"]].astype(int)
    row_metrics = {"test_rows": int(len(y_test)), "test_positive_rows": int(y_test.sum()),
                   "test_base_rate": float(y_test.mean()) if len(y_test) else None}
    if 0 < y_test.sum() < len(y_test):
        p = S[m["test"]]
        row_metrics["test_average_precision"] = round(float(average_precision_score(y_test, p)), 4)
        row_metrics["test_roc_auc"] = round(float(roc_auc_score(y_test, p)), 4)

    # ---- thresholds on VAL, final numbers on TEST
    vals = S[m["val"]]
    cand = np.unique(np.quantile(vals, QUANTILES)) if len(vals) else np.array([0.5])
    thr, val_metrics = pick_threshold(S, grid, b["val_lo"], b["val_hi"], cand, fa_budget)
    test_gbm = evaluate_scores(S, grid, thr, b["test_lo"], b["test_hi"])

    S_naive = grid.feats["er15"].astype(np.float32)
    thr_n, val_naive = pick_threshold(S_naive, grid, b["val_lo"], b["val_hi"], [1, 2, 3, 5, 8, 12, 20, 40], fa_budget)
    test_naive = evaluate_scores(S_naive, grid, thr_n, b["test_lo"], b["test_hi"])
    S_z = detector_score(grid, True)
    test_z = evaluate_scores(S_z, grid, 4.0, b["test_lo"], b["test_hi"])
    test_z_nosupp = evaluate_scores(detector_score(grid, False), grid, 4.0, b["test_lo"], b["test_hi"])

    # ---- global feature importance (permutation, average precision) on a val sample
    importance: Dict[str, float] = {}
    Xv, yv = stack(grid.feats, m["val"]), grid.y[m["val"]].astype(int)
    if 0 < yv.sum() < len(yv):
        idx = rng.choice(len(yv), size=min(30_000, len(yv)), replace=False)
        if yv[idx].sum() > 0:
            pi = permutation_importance(clf, Xv[idx], yv[idx], scoring="average_precision", n_repeats=3,
                                        random_state=seed)
            importance = dict(sorted(zip(FEATURE_NAMES, map(float, pi.importances_mean)),
                                     key=lambda kv: -kv[1]))
    ref = stack(grid.feats, m["fit"])
    q1, med, q3 = np.percentile(ref, [25, 50, 75], axis=0)
    ref_stats = {"median": med, "scale": np.maximum((q3 - q1) / 1.349, ref.std(axis=0) * 0.1 + 1e-6)}

    return {
        "model": clf, "S": S, "S_naive": S_naive, "S_z": S_z, "threshold": float(thr), "masks": m,
        "metrics": {
            "protocol": {"horizon_min": grid.horizon_w * grid.freq_min, "window_min": grid.freq_min,
                         "train_rows": int(len(y_fit)), "train_positive_rows": n_pos, **b},
            "row_level": row_metrics,
            "val": {"gbm": val_metrics, "naive_error_count": val_naive},
            "test": {"gbm_predictor": test_gbm, "naive_error_count": test_naive,
                     "robust_z_detector_z4": test_z, "robust_z_without_spike_suppression": test_z_nosupp},
            "naive_threshold_errors_15min": float(thr_n),
        },
        "importance": importance, "ref_stats": ref_stats,
    }


def explain_cells(grid: Grid, ref_stats: Dict, rr: np.ndarray, tt: np.ndarray, k: int = 3) -> List[str]:
    """Short 'why' for alerts: the k features furthest above what is typical in training."""
    out = []
    for r, t in zip(rr, tt):
        x = np.array([grid.feats[n][r, t] for n in FEATURE_NAMES], dtype=np.float64)
        dev = (x - ref_stats["median"]) / ref_stats["scale"]
        top = np.argsort(-dev)[:k]
        out.append("; ".join(f"{FEATURE_NAMES[i]}={x[i]:.3g} (typical {ref_stats['median'][i]:.3g})"
                             for i in top if dev[i] > 0))
    return out
