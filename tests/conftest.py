import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_anomaly.kinematics import build_track  # noqa: E402


def make(tid, start, velocity, seconds=8.0, cls="car", t0=0.0, noise=0.05, fps=10, path=None):
    """A vehicle on a straight line (or any path function) with camera jitter."""
    rng = np.random.default_rng(tid)
    t = np.arange(0, seconds, 1 / fps)
    xy = np.array([path(x) for x in t]) if path else np.array(start) + np.outer(t, velocity)
    return build_track(tid, cls, t + t0, xy + rng.normal(0, noise, xy.shape))


@pytest.fixture
def car():
    return make


@pytest.fixture(scope="session")
def ensemble():
    from traffic_anomaly.models import Ensemble

    return Ensemble(ROOT / "models")


def road(direction=1, n=14, speed=10.0, first=1):
    """Ordinary one-way traffic on two lanes."""
    out = []
    for i in range(n):
        v = speed * (0.9 + 0.02 * (i % 10))
        out.append(make(first + i, (-40 * direction, 3.5 * (i % 2)), (v * direction, 0), 80 / v, t0=i * 1.7, cls="motorcycle" if i % 3 == 0 else "car"))
    return out
