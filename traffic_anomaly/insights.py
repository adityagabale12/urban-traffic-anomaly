"""What the footage says about the road itself, not just about single drivers."""

from __future__ import annotations

import numpy as np

from .features import Scene
from .schema import DT, Track


def traffic_flow(tracks: list[Track], seconds: float) -> dict:
    """Vehicles in view and how freely they move, second by second."""
    n = max(int(np.ceil(seconds)), 1)
    veh = [k for k in tracks if k.is_vehicle and not getattr(k, "parked", False)]
    count, speed = np.zeros(n), np.full(n, np.nan)
    buckets: list[list[float]] = [[] for _ in range(n)]
    for k in veh:
        for s in range(int(k.t[0]), min(int(k.t[-1]) + 1, n)):
            m = (k.t >= s) & (k.t < s + 1)
            if m.any():
                count[s] += 1
                buckets[s].append(float(k.speed[m].mean()))
    for s, b in enumerate(buckets):
        if b:
            speed[s] = np.mean(b)
    moving = np.concatenate([k.speed for k in veh]) if veh else np.zeros(0)
    moving = moving[moving > 2.5]
    free = float(np.quantile(moving, 0.65)) if len(moving) else 8.0
    state = []
    for s in range(n):
        if count[s] < 1 or np.isnan(speed[s]):
            state.append("empty")
            continue
        ratio = speed[s] / free
        state.append("jammed" if ratio < 0.25 and count[s] >= 4 else "slow" if ratio < 0.55 and count[s] >= 3 else "moving")
    busy = [x for x in state if x != "empty"]
    return dict(
        vehicles=[int(c) for c in count], speed=[None if np.isnan(v) else round(float(v) * 3.6, 1) for v in speed],
        state=state, free_speed=round(free * 3.6, 1),
        share_slow=round(sum(x != "moving" for x in busy) / max(len(busy), 1), 3),
        share_jammed=round(sum(x == "jammed" for x in busy) / max(len(busy), 1), 3),
    )  # fmt: skip


def speeds(tracks: list[Track], limit: float | None) -> dict | None:
    """Typical speed and the 85th percentile, the figure engineers use to judge a limit."""
    v = [float(np.quantile(k.speed, 0.7)) * 3.6 for k in tracks if k.is_vehicle and k.quality > 0.3 and not getattr(k, "parked", False)]
    v = [x for x in v if x > 5]
    if len(v) < 5:
        return None
    hist, edges = np.histogram(v, bins=np.arange(0, max(v) + 10, 10))
    out = dict(vehicles=len(v), median=round(float(np.median(v))), p85=round(float(np.quantile(v, 0.85))), top=round(max(v)),
               hist=[int(x) for x in hist], bins=[int(e) for e in edges])  # fmt: skip
    if limit:
        out["over"] = int(sum(x > limit * 1.05 for x in v))
    return out


def crossing(tracks: list[Track], scene: Scene, seconds: float, walk: float = 1.0) -> dict | None:
    """How long would someone on foot wait for a safe gap at the busiest cross-section?

    Walking speed 1.0 m/s suits children and older people (healthy adults manage about 1.3).
    """
    veh = [k for k in tracks if k.is_vehicle and k.speed.max() > 3 and k.quality > 0.15]
    if len(veh) < 6 or seconds < 20 or not len(scene.pts):
        return None
    ends = np.array([k.xy[-1] - k.xy[0] for k in veh])
    ln = np.linalg.norm(ends, axis=1)
    if (ln > 8).sum() < 5:
        return None
    axis = ends[ln > 8] / ln[ln > 8, None]
    axis = axis * np.sign(axis @ axis[0])[:, None]
    axis = axis.mean(0)
    if np.linalg.norm(axis) < 0.8:  # traffic in every direction: a junction has no single cross-section
        return None
    axis /= np.linalg.norm(axis)
    side = np.array([-axis[1], axis[0]])
    s_all = [(k.xy @ axis, k.xy @ side, k.t) for k in veh]
    lines = np.quantile(np.concatenate([s for s, _, _ in s_all]), np.linspace(0.2, 0.8, 9))
    best = None
    for line in lines:
        cross, lateral = [], []
        for s, d, t in s_all:
            j = np.flatnonzero(np.diff(np.sign(s - line)))
            if len(j):
                cross.append(t[j[0]])
                lateral.append(d[j[0]])
        if best is None or len(cross) > len(best[0]):
            best = (cross, lateral)
    times, lateral = np.sort(best[0]), np.array(best[1])
    if len(times) < 5:
        return None
    width = float(np.clip(np.quantile(lateral, 0.95) - np.quantile(lateral, 0.05) + 3.2, 3.5, 30))
    need = width / walk + 1.5  # half a breath to look, then walk
    grid = np.arange(0, seconds - 1, 0.25)
    nxt = np.r_[times, seconds + need]  # nothing is known after the clip, so be generous only there
    wait_ok = np.array([nxt[np.searchsorted(times, g)] - g >= need for g in grid])
    waits, w = [], 0.0
    for ok in wait_ok[::-1]:
        w = 0.0 if ok else w + 0.25
        waits.append(w)
    edge = np.flatnonzero(np.diff(np.r_[0, wait_ok.astype(int), 0]))
    safe = [[round(float(grid[a]), 1), round(float(grid[min(b, len(grid) - 1)]), 1)] for a, b in zip(edge[::2], edge[1::2])]
    return dict(safe=safe, width=round(width, 1), need=round(need, 1), safe_share=round(float(wait_ok.mean()), 3),
                typical_wait=round(float(np.mean(waits)), 1), longest_wait=round(float(np.max(waits)), 1),
                per_minute=round(len(times) / seconds * 60, 1), gaps=int(np.sum(np.diff(np.r_[0, wait_ok.astype(int)]) == 1)))  # fmt: skip


def mark_parked(tracks: list[Track]) -> None:
    """Cars that sit still from the first to the last moment we see them are furniture."""
    for k in tracks:
        spread = np.linalg.norm(np.quantile(k.xy, 0.95, axis=0) - np.quantile(k.xy, 0.05, axis=0))
        k.parked = bool(k.is_vehicle and spread < 3.0 and len(k) * DT > 4)
