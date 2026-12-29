"""Pixels to metres.

A car far from the camera covers fewer pixels per second than a near one at the
same speed, so speed measured in pixels means nothing. We map the road surface to
metres with a homography. Two ways to get it:

* the user marks four corners of a patch of road and types its size, or
* we estimate it from how vehicle size grows down the frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

HEIGHT_M = {"person": 1.65, "car": 1.55, "motorcycle": 1.45, "bicycle": 1.5, "bus": 3.1, "truck": 2.7}


@dataclass
class Ground:
    H: np.ndarray  # 3x3, image pixels -> metres
    source: str  # "marked", "estimated" or "flat"
    horizon: float | None = None

    def to_metres(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        p = np.c_[pts, np.ones(len(pts))] @ self.H.T
        return p[:, :2] / p[:, 2:3]

    def metres_per_pixel(self, pts: np.ndarray) -> np.ndarray:
        """Worst-direction ground distance covered by one pixel: how blurry is this spot?"""
        pts = np.asarray(pts, float).reshape(-1, 2)
        base = self.to_metres(pts)
        dx = np.linalg.norm(self.to_metres(pts + [1, 0]) - base, axis=1)
        dy = np.linalg.norm(self.to_metres(pts + [0, 1]) - base, axis=1)
        return np.maximum(dx, dy)


def from_marked(corners: list, width_m: float, length_m: float) -> Ground:
    """corners: far-left, far-right, near-right, near-left of a rectangle on the road."""
    src = np.array(corners, np.float32)
    if src.shape != (4, 2):
        raise ValueError("Mark exactly four corners.")
    if not cv2.isContourConvex(src.reshape(-1, 1, 2)) or cv2.contourArea(src) < 200:
        raise ValueError("The four corners must form a simple box on the road. Try marking them again.")
    if not (1 <= width_m <= 60 and 1 <= length_m <= 300):
        raise ValueError("Width should be 1 to 60 metres and length 1 to 300 metres.")
    dst = np.array([[0, length_m], [width_m, length_m], [width_m, 0], [0, 0]], np.float32)
    return Ground(cv2.getPerspectiveTransform(src, dst).astype(float), "marked")


def estimate(boxes: np.ndarray, classes: list[str], frame_w: int, frame_h: int) -> Ground:
    """Fit box height = k * (y - horizon) and read the camera geometry off the line.

    For a camera at height Hc over flat ground, an object of true height h standing at
    image row y is about h * (y - y0) / Hc pixels tall, where y0 is the horizon.
    Dividing by h puts every class on one line, whose slope is 1 / Hc.
    """
    true_h = np.array([HEIGHT_M[c] for c in classes]) if len(classes) else np.zeros(0)
    if len(boxes) < 12:
        return _flat(boxes, true_h, frame_w)
    y, ratio = boxes[:, 3], (boxes[:, 3] - boxes[:, 1]) / true_h
    inside = (boxes[:, 1] > 3) & (boxes[:, 3] < frame_h - 3) & (boxes[:, 0] > 3) & (boxes[:, 2] < frame_w - 3)
    y, ratio, bx = y[inside], ratio[inside], boxes[inside]
    if len(y) < 12 or np.ptp(y) < 0.12 * frame_h:
        return _flat(bx, true_h[inside], frame_w)

    slope, icpt = np.polyfit(y, ratio, 1)
    for _ in range(12):  # iteratively reweighted, so odd vehicles do not tilt the road
        res = np.abs(ratio - (slope * y + icpt))
        w = 1.0 / np.maximum(res, 0.3)
        slope, icpt = np.polyfit(y, ratio, 1, w=np.sqrt(w))
    horizon = -icpt / slope if slope > 1e-6 else -np.inf
    if slope * frame_h < 0.35 * np.median(ratio) or horizon > np.percentile(y, 3) - 2 or horizon < -4 * frame_h:
        return _flat(bx, true_h[inside], frame_w)

    # 0.98 W is a 54 degree lens: the middle of what phones and CCTV use. See training/speed_accuracy.py
    cam_h, f, cx = 1.0 / slope, 0.98 * frame_w, frame_w / 2
    # X = (u - cx) * Hc / (v - y0),  Z = f * Hc / (v - y0)
    H = np.array([[cam_h, 0, -cam_h * cx], [0, 0, f * cam_h], [0, 1, -horizon]], float)
    return Ground(H, "estimated", float(horizon))


def _flat(boxes, true_h, frame_w) -> Ground:
    """Looking straight down, or too little evidence: one scale for the whole frame."""
    if len(boxes):
        # seen from above, the long side of a car is its length
        longest = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        scale = float(np.median(longest)) / 4.0
    else:
        scale = frame_w / 40.0
    s = 1.0 / max(scale, 1e-3)
    return Ground(np.array([[s, 0, 0], [0, -s, 0], [0, 0, 1.0]]), "flat")
