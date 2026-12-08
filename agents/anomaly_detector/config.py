from dataclasses import dataclass, field

VERSION = "a2-0.5"   # 0.5: main signal = suspicious errors (error lines minus templates harmless in training)
                     # 0.4: rare templates counted on all past data (rolling), not a frozen training snapshot


@dataclass
class Config:
    window_min: int = 5
    baseline_windows: int = 288        # previous 24 h
    z_hard: float = 4.0
    z_soft: float = 2.5
    spike_volume_z: float = 3.0
    rare_min_train_count: int = 5      # seen fewer times than this in training = rare
    merge_gap_min: int = 10
    cooldown_min: int = 60             # after an alert, stay quiet on that rack (chosen on validation)
    budget_per_day: float = 6.0        # alert moments per day, measured on training only
    budget_step: float = 0.5
    budget_max_tries: int = 4
    train_fraction: float = 0.7
    harmless_min_count: int = 20       # an error template needs this many training lines to be judged
    harmless_max_share: float = 0.05   # ...and fewer than 5% of them labelled anomalous -> harmless
    # MAD is usually 0 on quiet racks; the floor decides sensitivity. Tune on training data.
    mad_floor: dict = field(default_factory=lambda: {
        "error_ratio": 0.05, "susp_errors": 0.25, "new_templates": 1.0, "rare_templates": 1.0, "log_total": 0.25})
    # signal -> (count column, minimum) before the signal may count at all
    min_count: dict = field(default_factory=lambda: {
        "error_ratio": ("errors", 3), "susp_errors": ("susp_errors", 1), "new_templates": ("new_templates", 2),
        "rare_templates": ("rare_templates", 2)})


# Signals that can raise an alert. log_total is only used by the load-spike gate.
# susp_errors: on a quiet rack (baseline 0) one suspicious error line gives z = 1/0.25 = 4.
# error_ratio is still computed for the evidence, but no longer raises alerts (it counts harmless FATAL lines).
SIGNALS = ["susp_errors", "new_templates", "rare_templates"]
