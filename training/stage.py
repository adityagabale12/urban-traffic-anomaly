"""Stage incidents inside real footage by bending one vehicle's timeline.

    python training/stage.py clip.mp4 out.mp4 --car 11 --do wrong_way --at 20

With a fixed camera the empty road can be recovered as the median of many frames. We
lift one real vehicle off the road, paint the road back where it was, then play the
vehicle again with a different clock: backwards (wrong side), slowing to nothing
(sudden braking, then stopped on the road) or double speed. Lens, light, blur and
compression are all real, and we know to the frame when the incident happens.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic_anomaly import video  # noqa: E402
from traffic_anomaly.detector import Detector  # noqa: E402


def read_all(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def background(frames):
    pick = frames[:: max(1, len(frames) // 70)]
    rows = [np.median(np.stack([f[i : i + 60] for f in pick]), 0) for i in range(0, frames[0].shape[0], 60)]
    return np.concatenate(rows).astype(np.uint8)


def clock(kind: str, t0: float, t1: float, speed_up=1.0, hold=9.0):
    """Map seconds since the staged start -> moment in the vehicle's real recording."""
    if kind == "wrong_way":
        return lambda s: t1 - s * 0.8, (t1 - t0) / 0.8
    if kind == "speeding":
        return lambda s: t0 + s * 2.1, (t1 - t0) / 2.1
    if kind == "copy":  # same motion, new time: proves the editing itself does not raise alarms
        return lambda s: t0 + s, t1 - t0
    if kind == "stalled":  # drive in, brake within about a second, stay
        go = 0.45 * (t1 - t0)

        def f(s):
            if s < go:
                return t0 + s
            u = min(s - go, 1.1)
            return t0 + go + u - u * u / 2.2

        return f, go + 1.1 + hold
    raise ValueError(kind)


class Lift:
    """One vehicle cut out of its original frames."""

    def __init__(self, obs, frames, back, fps):
        self.o, self.frames, self.back, self.fps = obs, frames, back, fps
        self.h, self.w = back.shape[:2]

    def box(self, t, grow=0.16):
        b = np.array([np.interp(t, self.o.t, self.o.box[:, i]) for i in range(4)])
        gx, gy = (b[2] - b[0]) * grow, (b[3] - b[1]) * grow
        lim = [self.w, self.h] * 2
        return np.clip(b + [-gx, -gy * 0.6, gx, gy], 0, lim).astype(int)

    def cut(self, t):
        """(patch, soft mask, box) at real time t, sampled at the nearest frame."""
        i = int(np.clip(round(t * self.fps), 0, len(self.frames) - 1))
        x1, y1, x2, y2 = self.box(i / self.fps)
        p, b = self.frames[i][y1:y2, x1:x2], self.back[y1:y2, x1:x2]
        if p.size == 0:
            return None
        d = cv2.GaussianBlur(np.abs(p.astype(int) - b).max(2).astype(np.uint8), (5, 5), 0)
        m = (d > 20).astype(np.uint8)
        k = max(3, (min(p.shape[:2]) // 9) | 1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m[:] = 0
        if cs:
            big = max(cs, key=cv2.contourArea)
            cv2.drawContours(m, [cv2.convexHull(big)], -1, 1, -1)
        m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32), (5, 5), 0)
        return p, m[..., None], (x1, y1, x2, y2)


def stage(frames, fps, back, jobs, out_path, seconds=None, caption=""):
    """jobs: list of (observation, kind, start second). Returns truth records."""
    lifts = [(Lift(o, frames, back, fps), kind, at, *clock(kind, o.t[1], o.t[-2])) for o, kind, at in jobs]
    n = int((seconds or len(frames) / fps) * fps)
    truth = [dict(kind=k, start=at, end=min(at + dur, n / fps)) for _, k, at, _, dur in lifts]
    h, w = back.shape[:2]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n):
        t = i / fps
        f = frames[i % len(frames)].copy()
        for lift, *_ in lifts:  # remove the original pass of each borrowed vehicle
            if lift.o.t[0] - 0.3 <= t <= lift.o.t[-1] + 0.3:
                x1, y1, x2, y2 = lift.box(np.clip(t, lift.o.t[0], lift.o.t[-1]), 0.3)
                m = np.zeros((y2 - y1, x2 - x1), np.float32)
                e = max(2, min(m.shape) // 10)
                m[e:-e, e:-e] = 1
                m = cv2.GaussianBlur(m, (2 * e + 1, 2 * e + 1), 0)[..., None]
                f[y1:y2, x1:x2] = (f[y1:y2, x1:x2] * (1 - m) + back[y1:y2, x1:x2] * m).astype(np.uint8)
        layers = []
        for lift, _, at, fn, dur in lifts:
            if at <= t <= at + dur:
                c = lift.cut(fn(t - at))
                if c:
                    layers.append(c)
        for p, m, (x1, y1, x2, y2) in sorted(layers, key=lambda c: c[2][3]):  # nearest last
            f[y1:y2, x1:x2] = (f[y1:y2, x1:x2] * (1 - m) + p * m).astype(np.uint8)
        if caption:  # edited footage should always say so
            fs = w / 1300
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            cv2.rectangle(f, (0, h - th - 14), (tw + 16, h), (255, 255, 255), -1)
            cv2.putText(f, caption, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (29, 24, 20), 1, cv2.LINE_AA)
        vw.write(f)
    vw.release()
    return truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip"), ap.add_argument("out")
    ap.add_argument("--car", type=int, nargs="+", help="track ids; leave out to list them")
    ap.add_argument("--do", nargs="+", choices=["wrong_way", "stalled", "speeding", "copy"])
    ap.add_argument("--at", type=float, nargs="+")
    a = ap.parse_args()
    clip, obs, _ = video.watch(a.clip, Detector(Path(__file__).resolve().parents[1] / "models" / "yolov8n.onnx"))
    if not a.car:
        for o in obs:
            print(f"{o.id:4d} {o.cls:10s} {o.t[0]:5.1f}s to {o.t[-1]:5.1f}s")
        return
    frames = read_all(a.clip)
    by = {o.id: o for o in obs}
    for r in stage(frames, clip.fps, background(frames), [(by[c], k, s) for c, k, s in zip(a.car, a.do, a.at)], a.out):
        print(r)


if __name__ == "__main__":
    main()
