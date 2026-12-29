"""Traffic-engineering rules. No training needed, always explainable."""

from __future__ import annotations

import numpy as np

from .features import NAMES
from .schema import LEARNED

I = {n: i for i, n in enumerate(NAMES)}


def _ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def score(F: np.ndarray, limit_kmh: float | None = None) -> np.ndarray:
    """Per-type score in 0..1, columns follow LEARNED (column 0 = normal, left at 0)."""
    g = lambda n: F[:, I[n]]  # noqa: E731
    out = np.zeros((len(F), len(LEARNED)))
    moving = g("speed_mean") > 1.5
    out[:, 1] = moving * _ramp(g("oppose"), 0.7, 0.95) * _ramp(g("n_oppose"), 0.8, 2.2)
    # stopped, and either being passed by others or alone with a clear road where nobody else stops
    passed = _ramp(g("overtaken"), 0.5, 2)
    alone = _ramp(g("lead_gap"), 7, 14) * (1 - _ramp(g("stop_share"), 0.05, 0.3)) * np.maximum(_ramp(g("n_agree"), 0.8, 2), 0.8 * g("flow_now")) * (1 - _ramp(g("cross"), 0.3, 1.5))
    out[:, 2] = _ramp(g("still_share"), 0.7, 1.0) * _ramp(g("still_seconds"), 2, 5) * np.maximum(passed, alone * (0.3 + 0.35 * _ramp(g("still_seconds"), 5, 20)))
    rel = _ramp(g("speed_vs_others"), 1.4, 1.75) * (g("n_agree") >= 1) * _ramp(g("speed_mean"), 7.5, 9.5)
    if limit_kmh:
        over = _ramp(g("speed_mean") * 3.6, limit_kmh * 1.05, limit_kmh * 1.3)
        rel = np.maximum(rel * 0.7 * (g("speed_mean") * 3.6 > 0.9 * limit_kmh), over)
    out[:, 3] = rel
    out[:, 4] = _ramp(-g("acc_min"), 3.4, 5.2) * _ramp(g("speed_drop"), 3.0, 5.5)
    out[:, 5] = _ramp(g("side_swing"), 1.3, 2.5) * _ramp(g("speed_mean"), 2.5, 4) * (g("turn_total") < 0.6)
    return out


def plain_facts(F: np.ndarray, straight: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Evidence that needs no vote, however unfamiliar the scene looks to the models.

    Returns (certain, worth a look). `straight` says whether this is a plain stretch of road:
    in a junction, standing alone at the front simply means the light is red.
    """
    g = lambda n: F[:, I[n]]  # noqa: E731
    wrong = (g("oppose") > 0.94) & (g("n_oppose") > 2.5) & (g("speed_mean") > 2) & (g("turn_total") < 0.8)
    # neighbours still rolling past rules out a red light, where everyone waits together
    gone_round = (g("still_seconds") > 8) & (g("overtaken") >= 3) & (g("flow_now") >= 0.6) & (g("stop_share") < 0.25) & (g("still_share") > 0.95)
    # alone on a clear stretch that several others drove straight through
    alone = (g("still_seconds") > 8) & (g("lead_gap") > 14) & (g("n_agree") > 2.5) & (g("stop_share") < 0.03) & (g("flow_count") < 2)
    return wrong | gone_round, alone & (straight > 0.8)


def version_one(F: np.ndarray) -> np.ndarray:
    """The thresholds from the first version of this project, kept as a baseline.

    Wrong way = more than 150 degrees from one global flow direction, sudden stop =
    20 km/h lost inside the window, abnormal speed = above 120 km/h or below 2 km/h.
    """
    g = lambda n: F[:, I[n]]  # noqa: E731
    hit = (g("speed_drop") * 3.6 > 20) | (g("speed_mean") * 3.6 > 120) | (g("speed_mean") * 3.6 < 2)
    return hit
