"""Multi-object tracker in the style of ByteTrack (Zhang et al., ECCV 2022).

Each road user gets a constant-velocity Kalman filter. Confident detections are
matched first; weak ones are then used only to keep existing tracks alive, which
is what stops a scooter from getting a new id every time a bus passes in front.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda m: (m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


class _Kalman:
    """State: centre x, centre y, width, height and their velocities (per second)."""

    def __init__(self, box: np.ndarray):
        self.x = np.zeros(8)
        self.x[:4] = self._z(box)
        size = max(self.x[3], 8.0)
        self.P = np.diag([size * 0.1] * 4 + [size * 2.0] * 4) ** 2

    @staticmethod
    def _z(b):
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])

    def predict(self, dt: float):
        F = np.eye(8)
        F[range(4), range(4, 8)] = dt
        size = max(self.x[3], 8.0)
        q = np.array([0.06] * 4 + [0.9] * 4) * size * np.sqrt(dt * 10)
        self.x = F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 2.0)
        self.P = F @ self.P @ F.T + np.diag(q**2) * 0.35

    def update(self, box: np.ndarray, score: float):
        size = max(self.x[3], 8.0)
        R = np.eye(4) * (0.05 * size * (1.6 - min(score, 1.0))) ** 2
        S = self.P[:4, :4] + R
        K = np.linalg.solve(S, self.P[:4, :]).T
        self.x = self.x + K @ (self._z(box) - self.x[:4])
        self.P = self.P - K @ self.P[:4, :]

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class _Tracklet:
    def __init__(self, tid, box, score, cls, t):
        self.id, self.kf, self.hits, self.last = tid, _Kalman(box), 1, t
        self.votes = Counter({int(cls): float(score)})
        self.rows = [(t, *box, score)]

    def add(self, box, score, cls, t):
        self.kf.update(box, score)
        self.hits += 1
        self.last = t
        self.votes[int(cls)] += float(score)
        self.rows.append((t, *box, score))


class Tracker:
    def __init__(self, high: float = 0.35, new: float = 0.45, max_gap: float = 1.2):
        self.high, self.new, self.max_gap = high, new, max_gap
        self.active: list[_Tracklet] = []
        self.done: list[_Tracklet] = []
        self._next, self._t = 1, None

    @staticmethod
    def _group(cls_id):
        # a car may flicker to "truck", never to "person"
        return 0 if cls_id == 0 else 1 if cls_id in (1, 3) else 2

    def _match(self, tracks, boxes, classes, floor):
        if not tracks or not len(boxes):
            return [], list(range(len(tracks))), list(range(len(boxes)))
        pred = np.array([k.kf.box for k in tracks])
        score = iou_matrix(pred, boxes)
        # small fast objects can move a full box between frames: allow a centre-distance match
        pc, bc = (pred[:, :2] + pred[:, 2:]) / 2, (boxes[:, :2] + boxes[:, 2:]) / 2
        dist = np.linalg.norm(pc[:, None] - bc[None], axis=2)
        diag = np.linalg.norm(pred[:, 2:] - pred[:, :2], axis=1)[:, None]
        score = np.maximum(score, 0.55 - 0.6 * dist / (diag + 1e-6))
        tg = np.array([self._group(k.votes.most_common(1)[0][0]) for k in tracks])
        bg = np.array([self._group(c) for c in classes])
        score[tg[:, None] != bg[None]] = -1
        ri, ci = linear_sum_assignment(-score)
        pairs = [(r, c) for r, c in zip(ri, ci) if score[r, c] >= floor]
        mr, mc = {r for r, _ in pairs}, {c for _, c in pairs}
        return pairs, [i for i in range(len(tracks)) if i not in mr], [j for j in range(len(boxes)) if j not in mc]

    def step(self, t: float, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray):
        dt = 0.1 if self._t is None else max(t - self._t, 1e-3)
        self._t = t
        for k in self.active:
            k.kf.predict(dt)

        strong = scores >= self.high
        sb, ss, sc = boxes[strong], scores[strong], classes[strong]
        wb, ws, wc = boxes[~strong], scores[~strong], classes[~strong]

        pairs, left, fresh = self._match(self.active, sb, sc, 0.18)
        for r, c in pairs:
            self.active[r].add(sb[c], ss[c], sc[c], t)
        rest = [self.active[i] for i in left]
        for r, c in self._match(rest, wb, wc, 0.35)[0]:
            rest[r].add(wb[c], ws[c], wc[c], t)

        for j in fresh:
            if ss[j] >= self.new:
                self.active.append(_Tracklet(self._next, sb[j], ss[j], sc[j], t))
                self._next += 1

        alive = []
        for k in self.active:
            (alive if t - k.last <= self.max_gap else self.done).append(k)
        self.active = alive

    def finish(self) -> list[_Tracklet]:
        """All tracks seen often enough to be real, oldest first."""
        everything = self.done + self.active
        return sorted((k for k in everything if k.hits >= 5), key=lambda k: k.id)
