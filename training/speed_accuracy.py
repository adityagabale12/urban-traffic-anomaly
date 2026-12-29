"""How far off are speeds when nobody marks the road?

Real 3D boxes with real size variation are put on a flat road and photographed by
pinhole cameras of many heights, tilts and lenses. The estimated scale is then used to
measure known speeds.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_anomaly import geometry  # noqa: E402

DIMS = {"car": (4.0, 1.7, 1.55), "motorcycle": (2.0, 0.75, 1.55), "bus": (11, 2.55, 3.1), "truck": (7, 2.4, 2.8)}


def photograph(P, R, t, f, W, H):
    c = P @ R.T + t
    return np.c_[f * c[:, 0] / c[:, 2] + W / 2, f * c[:, 1] / c[:, 2] + H / 2], c[:, 2]


def camera(h, tilt, pan):
    a, b = np.radians(tilt), np.radians(pan)
    yaw = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    # world: x right, y forward, z up -> camera: x right, y down, z forward
    base = np.array([[1, 0, 0], [0, -np.sin(a), -np.cos(a)], [0, np.cos(a), -np.sin(a)]])
    R = base @ yaw
    return R, -R @ np.array([0, 0, h])


def one(rng, W=1280, H=720):
    h, tilt, pan = rng.uniform(3, 9), rng.uniform(4, 22), rng.uniform(-35, 35)
    f = W / (2 * np.tan(np.radians(rng.uniform(48, 72)) / 2))  # phone and CCTV lenses
    R, t = camera(h, tilt, pan)
    boxes, names, true, est_from = [], [], [], []
    for _ in range(60):
        cls = str(rng.choice(["car", "motorcycle", "bus", "truck"], p=[0.45, 0.4, 0.07, 0.08]))
        L, Wd, Hh = np.array(DIMS[cls]) * rng.normal(1, 0.08, 3)
        lane, v = rng.uniform(-6, 6), rng.uniform(5, 15)
        for y in np.arange(8, 45, 4.0):
            def corners(y0):
                return np.array([[lane + sx * Wd / 2, y0 + sy * L / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, Hh)])

            quad = []
            for y0 in (y, y + v * 0.4):
                uv, z = photograph(corners(y0), R, t, f, W, H)
                b = np.r_[uv.min(0), uv.max(0)]
                if (z < 1).any() or b[0] < 5 or b[1] < 5 or b[2] > W - 5 or b[3] > H - 5:
                    break
                quad.append(b + rng.normal(0, 0.02 * (b[3] - b[1]), 4))
            if len(quad) == 2:
                boxes.append(quad[0]), names.append(cls), true.append(v), est_from.append(quad)
    if len(boxes) < 40:
        return None
    g = geometry.estimate(np.array(boxes), names, W, H)
    err = []
    for (a, b), v in zip(est_from, true):
        p = g.to_metres([[(a[0] + a[2]) / 2, a[3]], [(b[0] + b[2]) / 2, b[3]]])
        if g.metres_per_pixel([[(a[0] + a[2]) / 2, a[3]]])[0] < 0.6:
            err.append(np.linalg.norm(p[1] - p[0]) / 0.4 / v)
    return (np.median(err), g.source, h, tilt) if len(err) > 10 else None


def main():
    rng = np.random.default_rng(0)
    rows = [r for r in (one(rng) for _ in range(400)) if r]
    bias = np.array([r[0] for r in rows])
    off = np.abs(bias - 1)
    out = dict(cameras=len(rows), typical_error=round(float(np.median(off)), 3), within_15=round(float((off < 0.15).mean()), 3), within_25=round(float((off < 0.25).mean()), 3),
               p90=round(float(np.quantile(off, 0.9)), 3), mean_ratio=round(float(np.mean(bias)), 3))  # fmt: skip
    print(out)
    for lo, hi in ((4, 9), (9, 15), (15, 22)):
        q = np.array([r[0] for r in rows if lo <= r[3] < hi])
        print(f"tilt {lo}-{hi}: ratio {np.median(q):.2f}, spread {np.quantile(q, 0.1):.2f} to {np.quantile(q, 0.9):.2f}, n {len(q)}", {s: sum(r[1] == s for r in rows if lo <= r[3] < hi) for s in ("estimated", "flat")})
    p = ROOT / "models" / "speed.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
