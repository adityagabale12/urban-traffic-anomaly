"""From a video file to clean trajectories in metres."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import geometry
from .detector import Detector
from .kinematics import build_track, stitch
from .schema import COCO, DT, SIZE, Track
from .tracker import Tracker, iou_matrix


class VideoError(ValueError):
    """Something about the file the user can fix. The message is shown to them as is."""


@dataclass
class Clip:
    path: str
    width: int
    height: int
    fps: float
    frames: int
    seconds: float


def probe(path: str | Path) -> Clip:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("This file could not be opened as a video. Try an MP4, MOV, AVI or MKV file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok:
            raise VideoError("The video opened but has no readable frames. It may be damaged or still copying.")
        h, w = frame.shape[:2]
        if n <= 0:  # some containers do not store a frame count
            n = 1
            while cap.grab():
                n += 1
        return Clip(str(path), w, h, float(fps), n, n / fps)
    finally:
        cap.release()


def first_frame(path: str | Path, at: float = 0.0) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if at:
        cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise VideoError("Could not read a picture from this video.")
    return frame


@dataclass
class Observation:
    """What the camera saw for one road user, before any interpretation."""

    id: int
    cls: str
    t: np.ndarray
    box: np.ndarray  # (n, 4) xyxy pixels
    score: np.ndarray


def watch(path, detector: Detector, rate: float = 10.0, progress: Callable[[float], None] | None = None):
    """Detect and track. Returns (clip, observations, camera shake in pixels per step)."""
    clip = probe(path)
    step = max(1, round(clip.fps / rate))
    cap = cv2.VideoCapture(str(path))
    tracker, shake, prev, i = Tracker(), [], None, 0
    try:
        while True:
            if i % step:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t = i / clip.fps
            tracker.step(t, *detector(frame))
            if (i // step) % 5 == 0:
                small = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev is not None:
                    (dx, dy), _ = cv2.phaseCorrelate(prev, small)
                    shake.append(float(np.hypot(dx, dy) * clip.width / 320))
                prev = small
                if progress:
                    progress(min(i / max(clip.frames, 1), 1.0))
            i += 1
    finally:
        cap.release()
    obs = []
    for k in tracker.finish():
        rows = np.array(k.rows)
        cid = k.votes.most_common(1)[0][0]
        obs.append(Observation(k.id, COCO[cid], rows[:, 0], rows[:, 1:5], rows[:, 5]))
    clip.seconds = i / clip.fps
    return clip, _drop_riders(obs), float(np.median(shake)) if shake else 0.0


def _drop_riders(obs: list[Observation]) -> list[Observation]:
    """YOLO sees a person *and* a motorcycle. A rider is not a pedestrian."""
    bikes = [o for o in obs if o.cls in ("motorcycle", "bicycle")]
    keep = []
    for o in obs:
        if o.cls != "person":
            keep.append(o)
            continue
        riding = 0
        for b in bikes:
            _, i, j = np.intersect1d(o.t.round(3), b.t.round(3), return_indices=True)
            if len(i):
                p, q = o.box[i], b.box[j]
                overlap = (np.minimum(p[:, 2], q[:, 2]) - np.maximum(p[:, 0], q[:, 0])) / (p[:, 2] - p[:, 0] + 1e-6)
                foot = (p[:, 3] > q[:, 1]) & (p[:, 3] < q[:, 3] + 0.15 * (q[:, 3] - q[:, 1]))
                riding += int(((overlap > 0.5) & foot).sum())
        # people inside cars and buses are also not on the road
        if riding < 0.4 * len(o.t):
            keep.append(o)
    return keep


def calibrate(obs: list[Observation], clip: Clip) -> geometry.Ground:
    boxes, names = [], []
    for o in obs:
        pick = np.linspace(0, len(o.t) - 1, min(len(o.t), 12)).astype(int)
        boxes.append(o.box[pick])
        names += [o.cls] * len(pick)
    B = np.concatenate(boxes) if boxes else np.zeros((0, 4))
    return geometry.estimate(B, names, clip.width, clip.height)


BLUR = 0.6  # metres of road under one pixel: beyond this a speed is a guess
MAX_G = 11.0  # m/s2: no road vehicle turns or brakes harder than this


def to_tracks(obs: list[Observation], ground: geometry.Ground, clip: Clip) -> list[Track]:
    """Bottom centre of each box, projected on the road, smoothed, sampled at 10 Hz."""
    out, spare = [], max((o.id for o in obs), default=0) + 1
    for o in obs:
        for part in _pieces(o, ground, clip):
            if out and any(k.id == part.id for k in out[-4:]):
                part.id, spare = spare, spare + 1
                part.obs.id = part.id
            out.append(part)
    joined, alias = stitch(out)
    parts = {k.id: k.obs for k in out}
    for k in joined:
        seen = [parts[i] for i, j in alias.items() if j == k.id]
        if len(seen) > 1:
            seen.sort(key=lambda o: o.t[0])
            k.obs = Observation(k.id, k.cls, *(np.concatenate([getattr(o, f) for o in seen]) for f in ("t", "box", "score")))
    return joined


def _pieces(o: Observation, ground, clip, depth=0) -> list[Track]:
    """One sighting becomes one track, or several if the tracker mixed up two vehicles.

    When two vehicles meet, the tracker can hand the id of one to the other. On the road
    that looks like an instant U-turn at 40 km/h, which nothing can do, so we cut there.
    """
    k = _project(o, ground, clip)
    if k is None:
        return []
    if depth < 3 and len(k) > 24 and k.quality > 0.2:
        turn = np.linalg.norm(np.gradient(k.vel, DT, axis=0), axis=1)
        turn[:6] = turn[-6:] = 0
        j = int(turn.argmax())
        if turn[j] > MAX_G:
            t = k.t[j]
            halves = []
            for m in (o.t < t - 0.15, o.t > t + 0.15):
                if m.sum() >= 5:
                    halves += _pieces(Observation(o.id, o.cls, o.t[m], o.box[m], o.score[m]), ground, clip, depth + 1)
            return halves
    return [k]


def _project(o: Observation, ground, clip) -> Track | None:
    b = o.box
    if ground.source == "flat":
        foot = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
    else:
        foot = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    # a box cut by the frame edge has a wrong centre, so those rows count for little
    m = max(3, 0.01 * clip.width)  # detectors rarely put a cut box exactly on the edge
    cut = (b[:, 0] < m) | (b[:, 2] > clip.width - m) | (b[:, 3] > clip.height - m) | (b[:, 1] < m)
    use = np.ones(len(b), bool)
    if ground.horizon is not None:
        use = foot[:, 1] > ground.horizon + 0.02 * clip.height
        if use.sum() < 5:
            return None
    mpp = np.full(len(b), np.inf)
    mpp[use] = ground.metres_per_pixel(foot[use])
    good = np.flatnonzero(use & ~cut & (mpp < BLUR))
    if len(good) < 9:  # never comes close enough to measure well: keep it, but do not judge it
        good = np.flatnonzero(use & ~cut)
        if len(good) < 5:
            return None
    sl = slice(good[0], good[-1] + 1)
    keep = np.arange(len(b))[sl][use[sl]]
    foot, t, score, cut, mpp = foot[keep], o.t[keep], o.score[keep], cut[keep], mpp[keep]
    size_px = np.median(np.minimum(b[keep, 2] - b[keep, 0], b[keep, 3] - b[keep, 1]))
    blur = float(np.median(mpp))
    # how much ground one pixel of box jitter covers decides how much we smooth and trust
    width = float(np.clip(0.28 + 0.9 * blur, 0.28, 0.75))
    k = build_track(o.id, o.cls, t, ground.to_metres(foot), width=width, weight=score * np.where(cut, 0.1, 1.0))
    if k is None or k.speed.max() > 70:  # 250 km/h is a broken track, not a vehicle
        return None
    k.quality = float(np.clip(1.25 - 1.6 * blur, 0, 1) * np.clip((size_px - 6) / 14, 0, 1))
    k.obs = Observation(o.id, o.cls, o.t, o.box, o.score)
    return k


def class_counts(tracks: list[Track]) -> dict:
    c = Counter(k.cls for k in tracks)
    return {n: c.get(n, 0) for n in SIZE if c.get(n)}


__all__ = ["Clip", "Observation", "VideoError", "calibrate", "class_counts", "first_frame", "iou_matrix", "probe", "to_tracks", "watch"]
