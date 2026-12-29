"""Describe two-to-three second pieces of motion relative to how others use the same spot.

Everything is measured against the *other* vehicles that passed the same place
(leave-one-out), so no camera needs its own settings: a two-way street, a flyover
and a junction each define their own idea of normal. It also means a wrong-side rider
can never vote for their own direction.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .schema import DT, HEAVY, SIZE, TWO_WHEELERS, Track

WIN, HOP = 32, 8  # 3.2 s windows every 0.8 s
RADIUS = 3.5  # metres: how far to look for others who used this spot
NEAR = 1.5  # metres: votes fade with this distance, so the opposite lane barely counts

NAMES = [
    "speed_mean", "speed_min", "speed_max", "speed_std", "speed_vs_others", "acc_min", "acc_max",
    "speed_drop", "agree", "oppose", "n_agree", "n_oppose", "turn_total", "yaw_abs", "side_std",
    "side_swing", "still_share", "still_seconds", "stop_share", "overtaken", "flow_now", "flow_count",
    "lead_gap", "lead_speed", "cross", "two_wheeler", "heavy",
]  # fmt: skip
CHANNELS = ["along", "across", "accel", "yaw", "side", "speed"]


class Scene:
    """Fast lookups over all road users in one clip."""

    def __init__(self, tracks: list[Track]):
        self.tracks = tracks
        self.vehicles = [k for k in tracks if k.is_vehicle]
        self.heading = {k.id: _headings(k) for k in tracks}
        self.pace = {k.id: pace(k) for k in tracks}
        pts, vel, owner, slow = [], [], [], []
        for i, k in enumerate(self.vehicles):
            pts.append(k.xy[::4]), vel.append(k.vel[::4]), owner.append(np.full(len(k.xy[::4]), i)), slow.append(self.pace[k.id][::4])
        self.pts = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.vel = np.concatenate(vel) if vel else np.zeros((0, 2))
        self.owner = np.concatenate(owner) if owner else np.zeros(0, int)
        self.slow = np.concatenate(slow) if slow else np.zeros(0)
        self.spd = np.hypot(self.vel[:, 0], self.vel[:, 1])
        self.tree = cKDTree(self.pts) if len(self.pts) else None
        self.index = {k.id: i for i, k in enumerate(self.vehicles)}

        # 1 = all traffic runs along one axis (a street), near 0 = traffic crosses (a junction)
        # (judged on well-seen vehicles: a crossing far behind the street does not make it a junction)
        clear = np.array([k.quality > 0.3 for k in self.vehicles], bool)
        use = (self.spd > 2.0) & clear[self.owner] if len(self.vel) else np.zeros(0, bool)
        ang = np.arctan2(self.vel[use, 1], self.vel[use, 0]) if use.any() else np.zeros(0)
        self.straight = float(np.abs(np.exp(2j * ang).mean())) if len(ang) > 20 else 0.0

        # who is where at each tick
        self.now = defaultdict(list)
        for i, k in enumerate(self.vehicles):
            for j, tick in enumerate(np.round(k.t / DT).astype(int)):
                self.now[int(tick)].append((i, j))
        # free-flowing speed of this road: ignores queues, which say nothing about normal pace
        moving = self.spd[self.spd > 2.5]
        self.typical = float(np.quantile(moving, 0.65)) if len(moving) else 6.0

    def spot(self, track_id: int, points: np.ndarray, direction: np.ndarray) -> dict:
        """How do other vehicles behave around these points?"""
        blank = dict(agree=0.0, oppose=0.0, cross=0.0, dir_same=None, dir_opp=None, speed=self.typical, stop=0.0)
        if self.tree is None:
            return blank
        hits = np.unique(np.concatenate([np.asarray(h, int) for h in self.tree.query_ball_point(points, RADIUS)])).astype(int)
        hits = hits[self.owner[hits] != self.index.get(track_id, -1)] if len(hits) else hits
        if not len(hits):
            return blank
        own, spd, vel = self.owner[hits], self.spd[hits], self.vel[hits]
        ids, inv = np.unique(own, return_inverse=True)
        n = len(ids)
        mv = spd > 1.0
        cnt = np.bincount(inv, mv, n)
        ux = np.bincount(inv, np.where(mv, vel[:, 0] / np.maximum(spd, 1e-6), 0), n)
        uy = np.bincount(inv, np.where(mv, vel[:, 1] / np.maximum(spd, 1e-6), 0), n)
        ms = np.bincount(inv, np.where(mv, spd, 0), n) / np.maximum(cnt, 1)
        slowest = np.full(n, np.inf)
        np.minimum.at(slowest, inv, self.slow[hits])
        d = np.linalg.norm(self.pts[hits][:, None] - points[None], axis=2).min(1)
        nearest = np.full(n, np.inf)
        np.minimum.at(nearest, inv, d)
        vote = np.exp(-0.5 * (nearest / NEAR) ** 2)
        ok = cnt > 0
        u = np.c_[ux, uy][ok]
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
        cos = u @ direction
        same, opp = cos > 0.5, cos < -0.5
        blank.update(
            agree=float(vote[ok][same].sum()), oppose=float(vote[ok][opp].sum()), cross=float(vote[ok][~same & ~opp].sum()),
            stop=float((vote * (slowest < 0.5)).sum() / vote.sum()),
            dir_same=u[same].mean(0) if same.any() else None, dir_opp=u[opp].mean(0) if opp.any() else None,
        )  # fmt: skip
        ref = ms[ok][same] if same.sum() >= 2 else ms[ok]
        if len(ref) >= 2:
            blank["speed"] = float(max(np.quantile(ref, 0.8), 0.8 * self.typical))
        return blank

    def around(self, k: Track, j: int, heading: np.ndarray):
        """Vehicle ahead, and whether neighbours going our way are moving right now."""
        gap, lead_speed, moving, count = 30.0, 10.0, 0, 0
        side = np.array([-heading[1], heading[0]])
        me = self.index.get(k.id, -1)
        for i, jj in self.now.get(int(round(k.t[j] / DT)), ()):
            if i == me:
                continue
            o = self.vehicles[i]
            rel = o.xy[jj] - k.xy[j]
            ahead, off = rel @ heading, rel @ side
            sp = float(np.hypot(*o.vel[jj]))
            if 0 < ahead < 30 and abs(off) < 1.9:
                g = ahead - (SIZE[k.cls][0] + SIZE[o.cls][0]) / 2
                if g < gap:
                    gap, lead_speed = max(g, 0.0), sp
            if abs(ahead) < 25 and abs(off) < 9 and self.heading[o.id][jj] @ heading > 0.5:
                count += 1
                moving += sp > 2.0
        return gap, lead_speed, (moving / count if count else 0.0), count


    def overtaken(self, k: Track, start: int, j: int, heading: np.ndarray) -> int:
        """How many vehicles went past while this one stood still?

        The question that separates a breakdown from a red light: in a queue nobody
        passes you, around a stalled car everybody does.
        """
        me, side = self.index.get(k.id, -1), np.array([-heading[1], heading[0]])
        behind, passed = set(), set()
        for tick in range(int(round(k.t[start] / DT)), int(round(k.t[j] / DT)) + 1, 5):
            for i, jj in self.now.get(tick, ()):
                if i == me or i in passed:
                    continue
                o = self.vehicles[i]
                rel = o.xy[jj] - k.xy[j]
                ahead = rel @ heading
                if abs(ahead) > 30 or abs(rel @ side) > 8:
                    continue
                if ahead < -1:
                    behind.add(i)
                # still rolling once well clear: a neighbour pulling up to the stop line is not
                elif ahead > 6 and i in behind and np.hypot(*o.vel[jj]) > 2.5 and self.heading[o.id][jj] @ heading > 0.5:
                    passed.add(i)
        return len(passed)


def pace(k: Track) -> np.ndarray:
    """Speed over a two-second baseline. A parked car's box jitters; it does not travel."""
    n = np.arange(len(k))
    a, b = np.clip(n - 10, 0, None), np.clip(n + 10, None, len(k) - 1)
    return np.linalg.norm(k.xy[b] - k.xy[a], axis=1) / np.maximum((b - a) * DT, DT)


def _headings(k: Track) -> np.ndarray:
    """Unit heading per sample; a stopped vehicle keeps the direction it last moved in."""
    sp = np.hypot(k.vel[:, 0], k.vel[:, 1])
    good = np.flatnonzero((sp > 0.8) & (pace(k) > 0.5))
    if not len(good):
        d = k.xy[-1] - k.xy[0]
        n = np.linalg.norm(d)
        return np.tile(d / n if n > 0.5 else [1.0, 0.0], (len(k), 1))
    last = good[np.clip(np.searchsorted(good, np.arange(len(k)), side="right") - 1, 0, None)]
    return k.vel[last] / sp[last, None]


def windows(scene: Scene, k: Track):
    """Yield (start, end, feature vector, sequence, spot info) for one track."""
    n = len(k)
    if n < 9:
        return
    sp, head = k.speed, scene.heading[k.id]
    ang = np.unwrap(np.arctan2(head[:, 1], head[:, 0]))
    yaw = np.gradient(ang) / DT
    still = scene.pace[k.id] < 0.4
    run = np.zeros(n)
    for i in range(n):
        run[i] = (run[i - 1] + DT if i else DT) if still[i] else 0.0

    starts = list(range(0, max(n - WIN, 0) + 1, HOP))
    if n > WIN and starts[-1] != n - WIN:
        starts.append(n - WIN)
    for a in starts:
        b = min(a + WIN, n)
        sl = slice(a, b)
        mid = (a + b) // 2
        own_dir = head[sl].mean(0)
        own_dir = own_dir / (np.linalg.norm(own_dir) + 1e-9)
        s = scene.spot(k.id, k.xy[[a + (b - a) // 8, mid, b - 1 - (b - a) // 8]], own_dir)
        votes = max(s["agree"] + s["oppose"], 0.8)

        # reference direction: where traffic here is supposed to go
        if s["oppose"] >= 1.2 and s["oppose"] > 2 * s["agree"]:
            ref = s["dir_opp"]
        elif s["agree"] >= 1:
            ref = s["dir_same"]
        else:
            ref = own_dir
        ref = ref / (np.linalg.norm(ref) + 1e-9)
        nrm = np.array([-ref[1], ref[0]])
        along, across = k.vel[sl] @ ref, k.vel[sl] @ nrm

        # sideways wander around a smooth curve, so a bend is not mistaken for swerving
        tt = np.linspace(-1, 1, b - a)
        off = (k.xy[sl] - k.xy[mid]) @ np.array([-own_dir[1], own_dir[0]])
        side = off - np.polyval(np.polyfit(tt, off, 2), tt)

        gap, lead, flow, count = scene.around(k, mid, own_dir)
        v, acc = sp[sl], k.acc[sl]
        waited = int(round(run[b - 1] / DT))
        passed = scene.overtaken(k, max(b - 1 - min(waited, 200), 0), b - 1, own_dir) if waited > 10 else 0
        peak = np.maximum.accumulate(v)
        f = np.array([
            v.mean(), v.min(), v.max(), v.std(), v.max() / s["speed"], acc.min(), acc.max(),
            float((peak - v).max()), s["agree"] / votes, s["oppose"] / votes, min(s["agree"], 8), min(s["oppose"], 8),
            abs(ang[b - 1] - ang[a]), np.abs(yaw[sl] * (v > 1)).mean(), side.std(), np.ptp(side),
            still[sl].mean(), min(run[b - 1], 45.0), s["stop"], min(passed, 6), flow, min(count, 8), gap, min(lead, 20.0), min(s["cross"], 8),
            float(k.cls in TWO_WHEELERS), float(k.cls in HEAVY),
        ])  # fmt: skip
        seq = np.c_[along / s["speed"], across / s["speed"], acc / 3.0, yaw[sl] * (v > 1), side, v / 10.0]
        if b - a < WIN:
            seq = seq[np.linspace(0, b - a - 1, WIN).round().astype(int)]
        yield a, b, f, np.clip(seq, -4, 4).astype(np.float32), s
