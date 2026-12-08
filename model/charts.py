"""The four Day-1 checkpoint charts (matplotlib, saved as PNG)."""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def checkpoint_charts(table: pd.DataFrame, episodes: pd.DataFrame, templates: pd.DataFrame, out_dir) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = table[table["parse_ok"] & table["ts_epoch"].notna()]
    t0 = ok["ts_epoch"].min()
    day = ((ok["ts_epoch"].to_numpy() - t0) // 86400).astype(int)
    n_days = int(day.max()) + 1
    dates = pd.to_datetime(t0 + np.arange(n_days) * 86400, unit="s", utc=True)
    paths = []

    # 1. log volume per day
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(dates, np.bincount(day, minlength=n_days), color="#4C78A8")
    ax.set_yscale("log"); ax.set_title("Log volume per day (log scale)"); ax.set_ylabel("lines")
    paths.append(_save(fig, out / "1_volume_per_day.png"))

    # 2. system error ratio per hour with failure episodes
    hour = ((ok["ts_epoch"].to_numpy() - t0) // 3600).astype(int)
    n_h = int(hour.max()) + 1
    ev = np.bincount(hour, minlength=n_h)
    er = np.bincount(hour[ok["is_error"].to_numpy()], minlength=n_h)
    hours = pd.to_datetime(t0 + np.arange(n_h) * 3600, unit="s", utc=True)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(hours, er / np.maximum(ev, 1), color="#E15759", lw=0.8, label="error ratio (ERROR+FATAL / all)")
    for s in episodes["start"] if len(episodes) else []:
        ax.axvline(s, color="black", alpha=0.12, lw=0.6)
    ax.plot([], [], color="black", alpha=0.4, label="failure episode start")
    ax.set_title("System error ratio per hour with failure episodes"); ax.legend(fontsize=8)
    paths.append(_save(fig, out / "2_error_ratio_with_episodes.png"))

    # 3. rack x day heatmap
    racks = sorted(ok["rack"].unique())
    rc = pd.Categorical(ok["rack"], categories=racks).codes
    heat = np.zeros((len(racks), n_days))
    np.add.at(heat, (rc, day), 1)
    fig, ax = plt.subplots(figsize=(10, max(3, 0.12 * len(racks) + 1.5)))
    im = ax.imshow(np.log1p(heat), aspect="auto", cmap="viridis",
                   extent=[0, n_days, len(racks), 0])
    ax.set_yticks(np.arange(len(racks)) + 0.5, labels=racks, fontsize=5)
    ax.set_xlabel("day"); ax.set_title("Events per rack per day (log1p)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    paths.append(_save(fig, out / "3_rack_heatmap.png"))

    # 4. top templates: normal vs alert
    top = templates.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(top))
    ax.barh(y + 0.2, top["count"] - top["alert_count"], height=0.4, label="normal lines", color="#59A14F")
    ax.barh(y - 0.2, top["alert_count"], height=0.4, label="alert lines", color="#E15759")
    ax.set_yticks(y, labels=[f"{r.event_id}: {str(r.event_template)[:50]}" for r in top.itertuples()], fontsize=7)
    ax.set_xscale("log"); ax.legend(fontsize=8); ax.set_title("Top templates: normal vs alert lines")
    paths.append(_save(fig, out / "4_top_templates_normal_vs_alert.png"))
    return paths


def _save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
