"""Clean, evenly sampled motion from raw positions."""

from __future__ import annotations

import numpy as np

from .schema import DT, Track


def local_linear(t_in, x_in, t_out, width, weight=None):
    """Gaussian-weighted local straight-line fit. Returns value and slope at t_out.

    Differentiating raw detections amplifies jitter, which is why version 1 reported
    sudden stops on steady traffic. Fitting a short line gives position and velocity
    together and copes with missing frames.
    """
    w = np.exp(-0.5 * ((t_in[None] - t_out[:, None]) / width) ** 2) + 1e-12
    if weight is not None:
        w = w * weight[None]
    d = t_in[None] - t_out[:, None]
    s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
    det = s0 * s2 - s1**2 + 1e-9
    y0, y1 = w @ x_in, (w[:, :, None] * d[:, :, None] * x_in[None]).sum(1)
    value = (s2[:, None] * y0 - s1[:, None] * y1) / det[:, None]
    slope = (s0[:, None] * y1 - s1[:, None] * y0) / det[:, None]
    return value, slope


def build_track(tid, cls, t, xy, label=None, width=0.28, weight=None, min_seconds=0.8) -> Track | None:
    """Resample to 10 Hz with smoothed position, velocity and along-track acceleration."""
    t, xy = np.asarray(t, float), np.asarray(xy, float)
    if len(t) < 5 or t[-1] - t[0] < min_seconds:
        return None
    grid = np.arange(np.ceil(t[0] / DT), np.floor(t[-1] / DT) + 1) * DT
    if len(grid) < 8:
        return None
    pos, vel = local_linear(t, xy, grid, width, weight)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    _, acc = local_linear(grid, speed[:, None], grid, 0.22)
    lab = None
    if label is not None:
        lab = np.asarray(label)[np.abs(t[None] - grid[:, None]).argmin(1)]
    return Track(tid, cls, grid, pos, lab, vel, acc[:, 0])


def stitch(tracks: list[Track], max_gap=2.5) -> tuple[list[Track], dict[int, int]]:
    """Rejoin a vehicle that was lost for a moment and came back with a new id.

    Without this, the second half of a stopped car's own track counts as "another vehicle
    that stops here", and a breakdown starts to look like a normal place to wait.
    Returns the joined tracks and a map from every old id to the id it lives on under.
    """
    group = lambda k: "p" if k.cls == "person" else "2" if k.cls in ("bicycle", "motorcycle") else "4"  # noqa: E731
    pairs = []
    for a in tracks:
        va = a.vel[-6:].mean(0)
        for b in tracks:
            gap = b.t[0] - a.t[-1]
            if a is b or not 0 < gap <= max_gap or group(a) != group(b):
                continue
            vb = b.vel[:6].mean(0)
            miss = np.linalg.norm(a.xy[-1] + (va + vb) / 2 * gap - b.xy[0])
            if miss < 1.2 + 0.9 * gap and np.linalg.norm(va - vb) < 2.5 + 3 * gap:
                pairs.append((miss + gap, a.id, b.id))
    after, before = {}, {}
    for _, a, b in sorted(pairs):
        if a not in after and b not in before:
            after[a], before[b] = b, a
    by = {k.id: k for k in tracks}
    out, alias = [], {}
    for k in tracks:
        if k.id in before:
            continue
        chain, i = [k], k.id
        while i in after:
            i = after[i]
            chain.append(by[i])
        for c in chain:
            alias[c.id] = k.id
        out.append(k if len(chain) == 1 else _join(chain))
    return out, alias


def _join(chain: list[Track]) -> Track:
    t = np.concatenate([c.t for c in chain])
    grid = np.arange(round(t[0] / DT), round(t[-1] / DT) + 1) * DT
    fill = lambda v: np.interp(grid, t, v)  # noqa: E731
    both = lambda f: np.stack([fill(np.concatenate([getattr(c, f)[:, i] for c in chain])) for i in (0, 1)], 1)  # noqa: E731
    first, votes = chain[0], {}
    for c in chain:
        votes[c.cls] = votes.get(c.cls, 0) + len(c)
    lab = None
    if first.label is not None:
        lab = np.concatenate([c.label for c in chain])[np.clip(np.searchsorted(t, grid + 1e-6) - 1, 0, None)]
    k = Track(first.id, max(votes, key=votes.get), grid, both("xy"), lab, both("vel"), fill(np.concatenate([c.acc for c in chain])))
    k.quality = float(np.average([c.quality for c in chain], weights=[len(c) for c in chain]))
    return k
