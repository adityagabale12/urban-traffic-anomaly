"""Build labelled windows from simulated scenes. Seeds keep train, tune and test apart."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from traffic_anomaly.features import Scene  # noqa: E402
from traffic_anomaly.incidents import collect  # noqa: E402
from traffic_anomaly.schema import LEARNED  # noqa: E402
from traffic_anomaly.simulate import TEST_LAYOUTS, TRAIN_LAYOUTS, simulate  # noqa: E402

LEARNABLE = LEARNED[1:]


def plan(split: str, n: int):
    """(layout, seed, incidents, rate, noise) for every scene of a split."""
    offset = {"train": 0, "tune": 200_000, "seen": 1_400_000, "unseen": 1_600_000}[split]
    layouts = TEST_LAYOUTS if split == "unseen" else TRAIN_LAYOUTS
    out = []
    for i in range(n):
        r = np.random.default_rng(offset + i)
        if split == "train":
            k = 0 if i % 4 == 0 else 6
        else:  # half the scenes are ordinary days with nothing wrong at all
            k = 0 if i % 2 == 0 else int(r.integers(1, 4))
        # brakes and speeding last a second or two, so training needs more of them
        odds = [0.14, 0.12, 0.30, 0.28, 0.16] if split == "train" else [0.2] * 5
        inc = tuple(str(x) for x in r.choice(LEARNABLE, k, p=odds))
        out.append((layouts[i % len(layouts)], offset + i, inc, float(r.uniform(0.18, 0.6)), float(r.uniform(0.7, 1.4))))
    return out


def window_label(k, a, b):
    lab = k.label[a:b]
    bad = lab[lab != "normal"]
    if not len(bad):
        return 0
    names, cnt = np.unique(bad, return_counts=True)
    name, c = names[cnt.argmax()], cnt.max()
    if name not in LEARNED:
        return -1
    need = 7 if name == "hard_brake" else 0.5 * (b - a)
    return LEARNED.index(name) if c >= need else -1


def scene_of(job):
    layout, seed, inc, rate, noise = job
    w = simulate(layout, 60, rate, inc, seed, noise)
    w.ordinary = not inc
    return w


def build(job):
    w = scene_of(job)
    F, S, where = collect(Scene(w.tracks), w.tracks)
    y = np.array([window_label(*r) for r in where], int)
    return F.astype(np.float32), S, y


def load(split: str, n: int):
    cache = Path(__file__).parent / "cache" / f"{split}_{n}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["F"], z["S"], z["y"]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = [p for p in pool.map(build, plan(split, n), chunksize=4) if len(p[2])]
    F, S, y = (np.concatenate([p[i] for p in parts]) for i in range(3))
    keep = y >= 0
    F, S, y = F[keep], S[keep], y[keep]
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, F=F, S=S, y=y)
    return F, S, y


def full(job):
    """One scene with everything the exam needs."""
    w = scene_of(job)
    scene = Scene(w.tracks)
    w.straight = scene.straight
    F, S, where = collect(scene, w.tracks)
    return w, F, S, where


def scenes(split: str, n: int):
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        yield from pool.map(full, plan(split, n), chunksize=2)
