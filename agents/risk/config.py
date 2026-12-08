from dataclasses import dataclass

VERSION = "a4-0.2"


@dataclass
class Config:
    window_min: int = 5            # Agent 4 decides at the END of an incident's first window (start + 5 min)
    escalate_min: int = 30         # target: the incident lasts >= this long ...
                                   # ... OR reaches racks that were not in its first window
    history_h: int = 24            # "incidents in the last 24 h" feature
    recur_h: int = 6               # "same rack had an incident that ended in the last 6 h"
    prior_strength: float = 5.0    # smoothing of the per-template past escalation rate (pseudo-incidents)
    tie_sec: float = 1.0           # same rule as Agent 3's simultaneous origin
    train_fraction: float = 0.7    # same split as Agent 2; the rate table is learned on training incidents only
    multi_racks: int = 2           # impact: 1 rack = single, 2-7 = multi, >= 8 = wide (8+ escalated 43% vs ~21% in training)
    wide_racks: int = 8
    # risk matrix: likelihood (any escalation hint?) x impact now. Chosen on TRAINING incidents
    # (escalation rate Low 16% / Med 34% / High 42%); see evaluation/evaluate_risk.py for dev-test.
    matrix: tuple = (("Low", "Low", "Med"),     # no hint   x single / multi / wide
                     ("Med", "Med", "High"))    # >= 1 hint x single / multi / wide
