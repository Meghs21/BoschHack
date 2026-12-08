from dataclasses import dataclass

VERSION = "a3-0.1"


@dataclass
class Config:
    window_min: int = 5
    gap_min: int = 60              # windows on ANY rack this close after the incident's last end = same incident
                                   # (chosen on TRAINING by evaluation/evaluate_incidents.py: lowest merged + split)
    same_rack_link_min: int = 60   # the same rack flagging again within this = same problem (matches Agent 2's cooldown)
    origin_tie_sec: float = 1.0    # racks whose first suspicious line is this close to the very first = "simultaneous"
    max_threads: int = 5
    max_evidence: int = 10
    app_share_for_job: float = 0.5  # >= this share of APP lines -> "application/job", else "system/hardware"
