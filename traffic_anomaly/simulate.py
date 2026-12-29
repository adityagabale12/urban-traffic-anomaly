"""Mixed-traffic simulator used to train and to test the anomaly models.

Labelled road incidents are rare and mostly locked behind request forms, so we make
our own: cars, two-wheelers, buses and people following the Intelligent Driver Model
(Treiber et al., 2000) on five road layouts, driving on the left. Incidents are then
injected with exact start and end times, and the clean paths are degraded the way a
real detector degrades them: jitter that grows with distance, gaps, broken ids and a
wrong scale factor.

`tee` and `bend` never appear in training. They are the exam.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import build_track, stitch
from .schema import SIZE, Track

TRAIN_LAYOUTS = ("oneway", "twoway", "cross")
TEST_LAYOUTS = ("tee", "bend")
INCIDENTS = ("wrong_way", "stalled", "speeding", "hard_brake", "weaving", "red_jump", "jaywalk")

MIX = {"car": 0.36, "motorcycle": 0.42, "truck": 0.07, "bus": 0.07, "bicycle": 0.08}
CRUISE = {"car": 11.0, "motorcycle": 10.5, "truck": 8.5, "bus": 8.5, "bicycle": 4.5}


class Path:
    def __init__(self, pts, name="", phase=None, stop=None):
        p = np.asarray(pts, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        self.s = np.arange(0, s[-1], 0.5)
        self.p = np.c_[np.interp(self.s, s, p[:, 0]), np.interp(self.s, s, p[:, 1])]
        d = np.gradient(self.p, axis=0)
        self.d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        self.length, self.name, self.phase, self.stop = self.s[-1], name, phase, stop

    def at(self, s):
        i = np.clip((np.asarray(s) * 2).astype(int), 0, len(self.s) - 1)
        extra = np.asarray(s) - self.s[i]
        return self.p[i] + self.d[i] * extra[..., None], self.d[i]


def _arc(c, r, a0, a1, n=30):
    a = np.linspace(a0, a1, n)
    return np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]


def layout(kind: str, rng) -> tuple[list[Path], list, float, dict]:
    """Return lane paths, pedestrian crossings and the half-size of the scene."""
    w = rng.uniform(3.2, 3.7)
    if kind == "oneway":
        n = rng.integers(2, 5)
        return [Path([[-65, (i - (n - 1) / 2) * w], [65, (i - (n - 1) / 2) * w]], f"L{i}") for i in range(n)], [([0, -n * w / 2 - 2], [0, n * w / 2 + 2])], 65, {}
    if kind == "twoway":
        n, gap = rng.integers(1, 4), rng.choice([0.0, 0.6, 2.0])
        out = []
        for i in range(n):
            y = gap / 2 + w * (i + 0.5)
            # keep left: heading +x means the lane sits at positive y (left of travel)
            out += [Path([[-65, y], [65, y]], f"E{i}"), Path([[65, -y], [-65, -y]], f"W{i}")]
        return out, [([5, -n * w - 3], [5, n * w + 3])], 65, {}
    if kind == "bend":
        r, n = rng.uniform(45, 80), rng.integers(1, 3)
        out = []
        for i in range(n):
            out.append(Path(_arc((0, -r), r + w * (i + 0.5), 2.4, 0.74), f"A{i}"))
            out.append(Path(_arc((0, -r), r - w * (i + 0.5), 0.74, 2.4), f"B{i}"))
        return out, [([0, -w * n - 2], [0, w * n + 2])], 60, {}
    # junctions: arms at 90 degrees, one signal phase per arm so greens never conflict
    arms = [0, 1, 2, 3] if kind == "cross" else [0, 1, 2]
    n = int(rng.integers(1, 3))
    box = n * w + 3
    out, L = [], 58
    rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # noqa: E731
    for ph, a in enumerate(arms):
        R = rot(a * np.pi / 2)
        for i in range(n):
            y = w * (i + 0.5)
            come = np.array([[-L, y], [-box, y]])
            routes = {}
            if (a + 2) % 4 in arms:
                routes["straight"] = np.vstack([come, [[L, y]]])
            if (a + 1) % 4 in arms:  # left turn, tight
                e = -(w * (i + 0.5))
                routes["left"] = np.vstack([come, _bez((-box, y), (e, y), (e, box)), [[e, L]]])
            if (a + 3) % 4 in arms and i == 0:  # right turn, wide
                e = w * 0.5
                routes["right"] = np.vstack([come, _bez((-box, y), (e, y), (e, -box)), [[e, -L]]])
            for name, p in routes.items():
                out.append(Path(p @ R.T, f"{a}{i}{name}", ph, L - box - 1.5))
    cross = [((rot(a * np.pi / 2) @ [-box - 1.5, -n * w - 2]), (rot(a * np.pi / 2) @ [-box - 1.5, n * w + 2])) for a in arms]
    return out, cross, L, dict(lane=float(w), lanes=n, box=float(box), arms=len(arms))


def _bez(a, b, c, n=16):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(a) + 2 * t * (1 - t) * np.array(b) + t**2 * np.array(c)


@dataclass
class Agent:
    id: int
    cls: str
    path: Path
    s: float
    v: float
    v0: float
    off: float
    kind: str | None = None
    at: float = 0.0
    phase: float = 0.0
    shift: float = 0.0
    reverse: bool = False
    began: float | None = None
    sway: tuple = (1.7, 24.0)  # metres side to side, metres per swing
    log: list = field(default_factory=list)


@dataclass
class World:
    tracks: list[Track]
    truth: list[dict]
    layout: str
    half: float
    paths: list
    clean: dict
    agent_of: dict = field(default_factory=dict)  # track id -> true road user
    shape: dict = field(default_factory=dict)  # road and signal details, for drawing


def simulate(kind: str, seconds=60, rate=0.35, incidents=(), seed=0, noise=1.0) -> World:
    rng = np.random.default_rng(seed)
    paths, crossings, half, shape = layout(kind, rng)
    junction = kind in ("cross", "tee")
    n_phase = len({p.phase for p in paths}) if junction else 1
    green, cycle = rng.uniform(7, 11), None
    cycle = (green + 2.5) * n_phase
    warm, dt = 18.0, 0.1
    agents, nid, step_n = [], 1, int((seconds + warm) / dt)
    truth, plan = [], []
    flow = rng.uniform(0.75, 1.2)
    names, probs = list(MIX), np.array(list(MIX.values()))
    for name in incidents:
        plan.append([warm + rng.uniform(3, seconds * 0.6), name])
    plan.sort(key=lambda p: p[0])

    def spawn(path, kind=None, **kw):
        nonlocal nid
        cls = str(rng.choice(names, p=probs / probs.sum()))
        if kind in ("speeding", "weaving") and cls in ("bicycle", "bus", "truck"):
            cls = str(rng.choice(["car", "motorcycle"]))
        v0 = CRUISE[cls] * flow * np.clip(rng.normal(1, 0.12), 0.7, 1.3)
        wander = 0.9 if cls in ("motorcycle", "bicycle") else 0.35
        a = Agent(nid, cls, path, 0.0, v0 * 0.9, v0, float(np.clip(rng.normal(0, wander), -1.4, 1.4)), kind)
        a.phase = rng.uniform(0, 6.28)
        a.sway = (rng.uniform(1.2, 2.2), rng.uniform(16, 32))
        for key, val in kw.items():
            setattr(a, key, val)
        nid += 1
        agents.append(a)
        return a

    for st in range(step_n):
        t = st * dt
        ph = int((t % cycle) // (green + 2.5)) if junction else None
        ph_ok = junction and (t % (green + 2.5)) < green

        # arrivals
        if rng.random() < rate * len({p.name[:2] for p in paths}) * dt / 1.6:
            p = paths[rng.integers(len(paths))]
            ahead = [a for a in agents if a.path.name[:2] == p.name[:2] and not a.reverse and a.s < 30]
            lead = min(ahead, key=lambda a: a.s, default=None)
            if lead is None or lead.s > 9 + SIZE[lead.cls][0] / 2:
                new = spawn(p)
                if lead:  # arrive at a pace that suits the gap, as anyone would
                    new.v = min(new.v, lead.v + np.sqrt(max(3.0 * (lead.s - 9), 0)))

        # injected incidents
        while plan and plan[0][0] <= t:
            _, name = plan.pop(0)
            if name == "red_jump" and not junction:
                continue
            if name == "wrong_way":
                straight = [p for p in paths if "left" not in p.name and "right" not in p.name]
                p = straight[rng.integers(len(straight))]
                a = spawn(p, "wrong_way", reverse=True, off=float(rng.choice([-1, 1]) * rng.uniform(0.6, 1.6)))
                a.s, a.v0 = p.length - 1, rng.uniform(3, 13)
                a.v = a.v0
                a.cls = str(rng.choice(["motorcycle", "motorcycle", "car", "car", "bicycle", "truck"]))
            elif name == "red_jump":
                opts = [p for p in paths if p.phase != ph and "straight" in p.name] or paths
                p = opts[rng.integers(len(opts))]
                a = spawn(p, "red_jump")
                a.s, a.v, a.v0 = max(p.stop - 28, 0), 9.0, rng.uniform(8, 12)
            elif name == "jaywalk":
                x = rng.uniform(-0.5, 0.5) * half * 0.6
                p = paths[rng.integers(len(paths))]
                c, d = p.at(p.length / 2 + x)
                nrm = np.array([-d[1], d[0]])
                a = Agent(nid, "person", Path([c - nrm * 9, c + nrm * 9]), 0.0, 1.2, rng.uniform(0.9, 1.7), 0.0, "jaywalk")
                nid += 1
                agents.append(a)
            else:
                mids = [a for a in agents if a.kind is None and a.cls != "person" and 0.12 * a.path.length < a.s < 0.42 * a.path.length and a.v > 4]
                if name in ("speeding", "weaving"):
                    a = spawn(paths[rng.integers(len(paths))], name)
                    if name == "speeding":
                        a.v0 = CRUISE["car"] * flow * rng.uniform(1.55, 2.4)
                        a.v = a.v0
                elif mids:
                    a = mids[rng.integers(len(mids))]
                    a.kind, a.at = name, a.s + rng.uniform(4, 0.3 * a.path.length)
                    if a.path.stop and a.at > a.path.stop - 12:
                        a.at = max(a.path.stop - rng.uniform(14, 26), a.s + 2)

        # ordinary people on the crossing and the footpath
        if crossings and rng.random() < 0.10 * dt:
            i = rng.integers(len(crossings))
            p0, p1 = crossings[i]
            if junction and ph != i:
                e = 1 if rng.random() < 0.5 else -1
                agents.append(Agent(nid, "person", Path([p0, p1][::e]), 0.0, 1.2, rng.uniform(1.0, 1.6), rng.uniform(-1, 1)))
                nid += 1

        # positions of everyone, once per step
        P = np.zeros((len(agents), 2))
        D = np.zeros((len(agents), 2))
        for i, a in enumerate(agents):
            c, d = a.path.at(a.s)
            o = a.off + a.shift
            if a.kind == "weaving":
                o += a.sway[0] * np.sin(2 * np.pi * a.s / a.sway[1] + a.phase)  # by distance: a stopped bike does not sway
            P[i] = c + np.array([-d[1], d[0]]) * o
            D[i] = -d if a.reverse else d
        V = np.array([a.v for a in agents]) if agents else np.zeros(0)
        Ln = np.array([SIZE[a.cls][0] for a in agents]) if agents else np.zeros(0)

        for i, a in enumerate(agents):
            lab = None
            if a.cls == "person":
                go = 1.0
                if a.kind is None:  # ordinary people look before they step out
                    nxt = P[i] + D[i] * 1.6
                    rel = nxt - P
                    ah, sd = (rel * D).sum(1), np.abs(rel[:, 0] * D[:, 1] - rel[:, 1] * D[:, 0])
                    threat = (V > 1) & (sd < 2.2) & (ah > -1) & (ah < 3 + 2.6 * V) & (Ln > 1)
                    here = np.abs((P[i] - P)[:, 0] * D[:, 1] - (P[i] - P)[:, 1] * D[:, 0]) < 2.0
                    go = 0.0 if (threat & ~here).any() else 1.0
                a.s += a.v0 * go * dt
                lab = a.kind
            else:
                rel = P - P[i]
                ahead, side = rel @ D[i], np.abs(rel @ np.array([-D[i][1], D[i][0]]))
                half_w = 1.25 if a.cls in ("motorcycle", "bicycle") else 1.75
                if a.kind == "speeding":
                    half_w = 1.0
                see = (ahead > 0.1) & (ahead < 45) & (side < half_w) & (D @ D[i] > (0.2 if not a.reverse else 2))
                ppl = np.array([o.cls == "person" for o in agents])
                see = np.where(ppl, (ahead > 0.1) & (ahead < 30) & (side < 1.6), see)
                gap, vl = 1e3, a.v
                if see.any():
                    j = np.flatnonzero(see)[ahead[see].argmin()]
                    gap, vl = max(ahead[j] - (Ln[i] + Ln[j]) / 2, 0.2), V[j]
                    ob = agents[j]
                    # squeeze past something that is going nowhere, or cut around if in a hurry
                    blocked = ob.kind == "stalled" and ob.v < 0.5 and gap < 14
                    if (blocked or (a.kind == "speeding" and gap < 30)) and abs(a.shift) < 0.1:
                        a.shift = 1e-3 + (2.6 if rng.random() < 0.5 else -2.6) * 0.04
                    if ob.kind == "stalled" and ob.v < 0.5 and gap < 25:
                        lab = "held"  # stuck behind the breakdown: neither normal nor to blame
                    held = ob.v < 0.6 and a.v < 0.6 and ob.log and ob.log[-1][3] == "held"
                    lab = "held" if held else lab
                if a.shift and abs(a.shift) < 2.6:
                    a.shift += np.sign(a.shift) * (2.6 if a.kind == "speeding" else 1.3) * dt
                v0 = a.v0
                bend = min(a.path.at(min(a.s + q, a.path.length))[1] @ a.path.at(a.s)[1] for q in (6, 14))
                if bend < 0.93:
                    v0 = min(v0, 5.5)
                if junction and a.path.stop and not a.reverse and a.kind != "red_jump" and a.s < a.path.stop:
                    if not (ph == a.path.phase and ph_ok):
                        d_stop = a.path.stop - a.s - Ln[i] / 2
                        if d_stop > a.v**2 / (2 * 2.8) - 1 and d_stop < gap:
                            gap, vl = max(d_stop, 0.2), 0.0
                amax, b, T, s0 = 1.6, 2.2, 1.1, 1.8
                if a.kind == "speeding":
                    amax, T, s0 = 3.0, 0.45, 1.0
                need = max(a.v**2 - vl * abs(vl), 0) / (2 * max(gap - 1.0, 0.3))  # braking that is really necessary
                want = s0 + max(0, a.v * T + a.v * (a.v - vl) / (2 * np.sqrt(amax * b)))
                acc = amax * (1 - (a.v / max(v0, 0.1)) ** 4 - (want / gap) ** 2)
                # nobody brakes harder than they must: firm at most, unless a crash is coming
                acc = float(np.clip(acc, -min(max(2.6, 1.1 * need), 8.0), amax))
                if a.kind == "stalled" and a.s >= a.at:
                    a.began = a.began or t
                    acc = -3.2
                    # the first moments of a breakdown look like any other stop, so they stay unlabelled
                    a.phase = a.phase + dt if a.v < 0.5 else -2.0
                    lab = "stalled" if a.phase > 0 else "held"
                if a.kind == "hard_brake" and a.s >= a.at:
                    a.began = a.began or t
                    if t - a.began < 1.1 and a.v > 0.6:
                        acc = -7.0
                    if t - a.began < 1.9:
                        lab = "hard_brake"
                if a.kind in ("wrong_way", "red_jump") or (a.kind == "weaving" and a.v > 3):
                    lab = a.kind
                if a.kind == "speeding" and a.v > 1.4 * CRUISE["car"] * flow:
                    lab = "speeding"
                a.v = max(a.v + acc * dt, 0.0)
                a.s += (-a.v if a.reverse else a.v) * dt
            if t >= warm:
                a.log.append((t - warm, P[i, 0], P[i, 1], lab or "normal"))
        gone = [a for a in agents if not (0 <= a.s <= a.path.length - 0.6)]
        agents = [a for a in agents if a not in gone]
        truth += gone
    everyone = truth + agents
    world = _observe(everyone, kind, half, paths, rng, noise)
    world.shape = dict(shape, green=float(green), gap=2.5, offset=warm)
    return world


def _observe(everyone, kind, half, paths, rng, noise) -> World:
    """Look at the clean world through an imperfect camera."""
    ang = rng.uniform(0, 2 * np.pi)
    cam = np.array([np.cos(ang), np.sin(ang)]) * half * 0.9
    scale = rng.uniform(0.82, 1.22) if noise else 1.0
    tracks, truth, clean, owner, nid = [], [], {}, {}, 1
    for a in everyone:
        if len(a.log) < 15:
            continue
        t = np.array([r[0] for r in a.log])
        xy = np.array([[r[1], r[2]] for r in a.log])
        lab = np.array([r[3] for r in a.log])
        # Harsh braking is defined by physics, not by intent: a driver who stands on the
        # brakes behind someone else's emergency stop counts too.
        if a.cls != "person" and len(xy) > 12:
            sp = np.linalg.norm(np.gradient(xy, 0.1, axis=0), axis=1)
            dec = -np.gradient(np.convolve(np.pad(sp, 2, mode="edge"), np.ones(5) / 5, "valid"), 0.1)
            harsh = np.convolve(dec > 4.2, np.ones(4), "same") >= 4
            harsh = np.convolve(harsh, np.ones(9), "same") > 0
            lab = lab.astype(object)
            lab = np.where(harsh & (lab == "normal"), "hard_brake", lab)
            lab = np.where(~harsh & (lab == "hard_brake"), "normal", lab)
            # between comfortable and harsh there is no right answer, so nobody is marked on it
            firm = np.convolve(dec > 2.9, np.ones(9), "same") > 0
            lab = np.where(firm & (lab == "normal"), "firm", lab)
        dist = np.linalg.norm(xy - cam, axis=1)
        seen = dist < half * rng.uniform(1.45, 1.8)
        if seen.sum() < 15:
            continue
        t, xy, lab, dist = t[seen], xy[seen], lab[seen], dist[seen]
        sig = noise * (0.04 + 0.0028 * dist)
        e = np.zeros_like(xy)
        white = rng.normal(size=xy.shape) * sig[:, None]
        for i in range(1, len(e)):  # box jitter is correlated from frame to frame
            e[i] = 0.7 * e[i - 1] + 0.71 * white[i]
        keep = rng.random(len(t)) > 0.10 * noise
        clean[a.id] = (a.cls, t, xy)
        cuts = np.flatnonzero(rng.random(len(t)) < 0.0012 * noise)
        for part in np.split(np.arange(len(t)), cuts):
            part = part[keep[part]]
            if len(part) < 12:
                continue
            k = build_track(nid, a.cls, t[part], (xy + e)[part] * scale, lab[part])
            if k is None:
                continue
            tracks.append(k)
            owner[nid] = a.id
            nid += 1
    tracks, alias = stitch(tracks)
    owner = {new: owner[new] for new in set(alias.values())}
    for k in tracks:
        for name in set(k.label) - {"normal"}:
            on = np.flatnonzero(k.label == name)
            for run in np.split(on, np.flatnonzero(np.diff(on) > 10) + 1):
                truth.append(dict(type=str(name), track=k.id, agent=owner[k.id], cls=k.cls, start=float(k.t[run[0]]), end=float(k.t[run[-1]])))
    return World(tracks, truth, kind, half, paths, clean, owner)
