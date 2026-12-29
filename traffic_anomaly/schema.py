"""Shared vocabulary: road-user classes, incident types and the Track container."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HZ = 10.0  # every trajectory is resampled to this rate before analysis
DT = 1.0 / HZ

# COCO ids we care about, mapped to the names shown in the app
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = ("bicycle", "car", "motorcycle", "bus", "truck")
TWO_WHEELERS = ("bicycle", "motorcycle")
HEAVY = ("bus", "truck")

# rough length and width in metres, used for calibration, gaps and drawing
SIZE = {
    "person": (0.5, 0.5),
    "bicycle": (1.8, 0.6),
    "motorcycle": (2.0, 0.8),
    "car": (4.2, 1.8),
    "bus": (11.0, 2.6),
    "truck": (8.0, 2.5),
}

# types the learned classifier can name, index 0 is "nothing wrong"
LEARNED = ("normal", "wrong_way", "stalled", "speeding", "hard_brake", "weaving")
# types found from the geometry between road users
CONTEXT = ("near_miss", "person_on_road")
OTHER = "unusual"


@dataclass
class Track:
    """One road user, in ground-plane metres, sampled at HZ."""

    id: int
    cls: str
    t: np.ndarray  # seconds, shape (n,)
    xy: np.ndarray  # metres, shape (n, 2)
    label: np.ndarray | None = None  # ground truth per sample, simulator only
    vel: np.ndarray = field(default=None, repr=False)
    acc: np.ndarray = field(default=None, repr=False)  # along-track acceleration
    quality: float = 1.0  # 0..1, how far we trust this trajectory

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.vel[:, 0], self.vel[:, 1])

    @property
    def is_vehicle(self) -> bool:
        return self.cls in VEHICLES

    def __len__(self) -> int:
        return len(self.t)
