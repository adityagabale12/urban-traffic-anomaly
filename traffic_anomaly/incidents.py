"""From window scores to incidents a person can read."""

from __future__ import annotations

import numpy as np

from .features import NAMES, WIN, Scene, pace, windows
from .models import JUDGES, Ensemble
from .schema import DT, LEARNED, OTHER, SIZE, Track

MIN_SECONDS = {"wrong_way": 1.6, "stalled": 3.0, "speeding": 0.8, "hard_brake": 0.5, "weaving": 2.0, OTHER: 2.4}


def collect(scene: Scene, tracks: list[Track]):
    """All windows of all vehicles, stacked."""
    F, S, where = [], [], []
    for k in tracks:
        if not k.is_vehicle:
            continue
        for a, b, f, s, _ in windows(scene, k):
            F.append(f), S.append(s), where.append((k, a, b))
    if not F:
        return np.zeros((0, len(NAMES))), np.zeros((0, WIN, 6), np.float32), []
    return np.array(F), np.array(S), where


def from_windows(where, F, verdict, threshold: float) -> list[dict]:
    """Merge neighbouring suspicious windows of one vehicle into single incidents."""
    # Two thresholds, as in edge detection: a run starts and continues on moderate suspicion,
    # but is only reported if it peaks above the high one or simply refuses to go away.
    low = 0.55 * threshold
    groups: dict[int, list[int]] = {}
    for i, (k, _, _) in enumerate(where):
        groups.setdefault(k.id, []).append(i)
    found = []
    for idx in groups.values():
        k = where[idx[0]][0]
        hot = [i for i in idx if verdict.prob[i] >= low]
        # windows overlap, so let neighbours settle on a type before cutting into runs:
        # braking hard and then standing still are two things, not one average
        best = {i: 1 + int((verdict.kinds[i, 1:] + 0.5 * sum(verdict.kinds[j, 1:] for j in (i - 1, i + 1) if j in idx)).argmax()) for i in hot}
        runs, cur = [], []
        for i in hot:
            if cur and (where[i][1] > where[cur[-1]][2] + 4 or best[i] != best[cur[-1]]):
                runs.append(cur)
                cur = []
            cur.append(i)
        if cur:
            runs.append(cur)
        for run in runs:
            w = verdict.prob[run]
            lasting = (where[run[-1]][2] - where[run[0]][1]) * DT >= 7.0 and w.mean() >= low + 0.04
            if w.max() < threshold and not lasting:
                continue
            kinds = (verdict.kinds[run] * w[:, None]).sum(0)
            kind = LEARNED[1 + int(kinds[1:].argmax())]
            named = kinds[1:].max() / w.sum()
            if named < 0.32:
                kind = OTHER
            a, b = where[run[0]][1], where[run[-1]][2]
            a, b = _trim(k, a, b, kind)
            secs = (b - a) * DT
            if len(k) < 12 and kind != "speeding":
                continue  # a one-second glimpse is enough to measure speed and nothing else
            if secs < MIN_SECONDS[kind]:
                continue
            # one lone hot window is weak evidence unless it is very sure
            if len(run) == 1 and kind not in ("hard_brake",) and w[0] < threshold:
                continue
            top = run[int(w.argmax())]
            sure = float(np.sort(w)[-2:].mean())
            if verdict.weak is not None and verdict.weak[run][w >= threshold].any():
                sure = 0.6
            found.append(dict(
                type=kind, track=k.id, cls=k.cls, start=float(k.t[a]), end=float(k.t[b - 1]),
                peak=float(k.t[(where[top][1] + where[top][2]) // 2]), confidence=sure,
                judges={n: round(float(verdict.judges[run, j].max()), 3) for j, n in enumerate(JUDGES)},
                features=F[top], features_at=k.xy[(where[top][1] + where[top][2]) // 2],
            ))  # fmt: skip
    return _one_breakdown(_join(found))


def _trim(k: Track, a: int, b: int, kind: str) -> tuple[int, int]:
    """Tighten the edges so the clip starts when the thing starts."""
    if kind == "stalled":
        slow = pace(k) < 0.5
        on = np.flatnonzero(slow[a:b])
        if len(on):  # it stood there before we were sure and may still stand there after
            a, b = a + on[0], a + on[-1] + 1
            while a > 0 and slow[a - 1]:
                a -= 1
            while b < len(k) and slow[b]:
                b += 1
    if kind == "hard_brake":
        j = a + int(k.acc[a:b].argmin())
        return max(j - 8, a), min(j + 9, b)
    return a, b


def _join(found: list[dict]) -> list[dict]:
    """Same vehicle, same type, short pause: one incident."""
    found.sort(key=lambda e: (e["track"], e["type"], e["start"]))
    out: list[dict] = []
    for e in found:
        p = out[-1] if out else None
        if p and p["track"] == e["track"] and p["type"] == e["type"] and e["start"] - p["end"] < 3.0:
            p["end"] = max(p["end"], e["end"])
            if e["confidence"] > p["confidence"]:
                p.update(confidence=e["confidence"], judges=e["judges"], peak=e["peak"], features=e["features"])
        else:
            out.append(e)
    return out


def _one_breakdown(found: list[dict]) -> list[dict]:
    """Everyone stuck behind a stalled car is stationary too. Report the first one only."""
    out: list[dict] = []
    stopped = [e for e in found if e["type"] == "stalled"]
    for e in sorted(found, key=lambda e: e["start"]):
        # braking that ends in the breakdown is part of the same story
        if e["type"] == "hard_brake" and any(p["track"] == e["track"] and -1 < p["start"] - e["end"] < 4 for p in stopped):
            continue
        if e["type"] == "stalled" and any(
            p["type"] == "stalled" and p["end"] > e["start"] and np.linalg.norm(p["features_at"] - e["features_at"]) < 14 for p in out
        ):
            continue
        out.append(e)
    return out


# ---------------------------------------------------------------- between road users

def _at(k: Track, tick: int):
    j = tick - int(round(k.t[0] / DT))
    return j if 0 <= j < len(k) else None


def near_misses(tracks: list[Track], horizon=1.6, merge=True) -> list[dict]:
    """Two road users on paths that would meet, and one of them has to react.

    Uses time to closest approach. A pair counts when they would pass within touching
    distance in under `horizon` seconds at a real closing speed, on crossing or
    opposing paths (following a car closely in a queue is not a near miss).
    """
    movers = [k for k in tracks if k.quality > 0.35]
    ticks: dict[int, list] = {}
    for k in movers:
        base = int(round(k.t[0] / DT))
        for j in range(0, len(k), 2):
            if (base + j) % 2 == 0:
                ticks.setdefault(base + j, []).append((k, j))
            elif j + 1 < len(k):
                ticks.setdefault(base + j + 1, []).append((k, j + 1))
    hits: dict[tuple, list] = {}
    for tick, here in ticks.items():
        if len(here) < 2:
            continue
        P = np.array([k.xy[j] for k, j in here])
        V = np.array([k.vel[j] for k, j in here])
        sp = np.hypot(V[:, 0], V[:, 1])
        dP, dV = P[None] - P[:, None], V[None] - V[:, None]
        close = -(dP * dV).sum(2)
        vv = (dV**2).sum(2) + 1e-6
        tca = close / vv
        miss = np.linalg.norm(dP + dV * tca[..., None], axis=2)
        # half-width of each body as seen along the direction they are closing in
        L = np.array([SIZE[k.cls] for k, _ in here]) / 2
        U = V / (sp[:, None] + 1e-6)
        n = np.stack([-dV[..., 1], dV[..., 0]], 2) / np.sqrt(vv)[..., None]
        ext = L[:, None, :1] * np.abs((n * U[:, None]).sum(2, keepdims=True)) + L[:, None, 1:] * np.abs(n[..., 0:1] * U[:, None, 1:] - n[..., 1:] * U[:, None, :1])
        reach = ext[..., 0] + ext[..., 0].T
        cos = (V @ V.T) / (sp[:, None] * sp[None] + 1e-6)
        bad = (tca > 0.05) & (tca < horizon) & (miss < reach * 0.8) & (np.sqrt(vv) > 3.5)
        bad &= (cos < 0.8) & (np.maximum(sp[:, None], sp[None]) > 3.0) & (np.linalg.norm(dP, axis=2) < 18)
        # a crawling vehicle has no reliable heading; people do at walking pace
        steady = sp > np.array([0.5 if k.cls == "person" else 1.6 for k, _ in here])
        bad &= steady[:, None] & steady[None]
        for i, j in zip(*np.nonzero(np.triu(bad, 1))):
            a, b = here[i], here[j]
            hits.setdefault((a[0].id, b[0].id), []).append((tick, tca[i, j], miss[i, j], a, b))
    out = []
    for (_, _), h in hits.items():
        if len(h) < 3:  # must hold for over half a second, not one noisy instant
            continue
        a, b = h[0][3][0], h[0][4][0]
        worst = min(h, key=lambda r: r[1])
        t0, t1 = h[0][0] * DT, h[-1][0] * DT
        gap, react = _closest(a, b, t0, t1 + 2.0)
        if gap > 2.5 or (gap > 0.8 and react < 2.5):
            continue  # they were never really close, or nobody needed to react
        fast, slow = (a, b) if a.speed.max() >= b.speed.max() else (b, a)
        vul = a if a.cls in ("person", "bicycle") else b if b.cls in ("person", "bicycle") else slow
        other = b if vul is a else a
        sure = float(np.clip(0.45 + 0.35 * (1 - worst[1] / horizon) + 0.1 * min(len(h), 4) / 2, 0, 0.97))
        out.append(dict(
            type="near_miss", track=other.id, other=vul.id, cls=other.cls, other_cls=vul.cls, start=float(t0 - 0.6),
            end=float(t1 + 0.8), peak=float(worst[0] * DT), confidence=sure, ttc=float(worst[1]), gap=float(gap),
            judges={"rules": round(sure, 3)}, features=None,
        ))  # fmt: skip
    return _same_culprit(out) if merge else out


def _same_culprit(found: list[dict]) -> list[dict]:
    """A rider on the wrong side nearly hits five people in ten seconds. That is one near miss
    with a count, shown at its closest moment, not five lines in the list."""
    out: list[dict] = []
    for e in sorted(found, key=lambda e: e["start"]):
        p = next((p for p in out if {p["track"], p["other"]} & {e["track"], e["other"]} and e["start"] - p["end"] < 4), None)
        if p is None:
            out.append(dict(e, times=1))
            continue
        n, end, start = p["times"] + 1, max(p["end"], e["end"]), p["start"]
        if (e["gap"], e["ttc"]) < (p["gap"], p["ttc"]):
            p.update(e)
        p.update(times=n, start=start, end=end)
    return out


def _extent(k: Track, i: int, u: np.ndarray) -> float:
    """Distance from the centre of a vehicle to its edge in direction u."""
    hl, hw = SIZE[k.cls][0] / 2, SIZE[k.cls][1] / 2
    v = k.vel[i] / (np.hypot(*k.vel[i]) + 1e-6)
    along, across = abs(u @ v), abs(u[0] * v[1] - u[1] * v[0])
    return float(min(hl / max(along, 1e-3), hw / max(across, 1e-3)))


def _closest(a: Track, b: Track, t0: float, t1: float):
    lo, hi = max(a.t[0], b.t[0], t0), min(a.t[-1], b.t[-1], t1)
    ticks = range(int(round(lo / DT)), int(round(hi / DT)) + 1)
    gap, react = 99.0, 0.0
    for tk in ticks:
        i, j = _at(a, tk), _at(b, tk)
        if i is None or j is None:
            continue
        rel = b.xy[j] - a.xy[i]
        dist = np.linalg.norm(rel) + 1e-6
        d = dist - _extent(a, i, rel / dist) - _extent(b, j, rel / dist)
        gap = min(gap, d)
        react = max(react, -a.acc[i], -b.acc[j])
    return max(gap, 0.0), react


def people_on_road(scene: Scene, tracks: list[Track]) -> list[dict]:
    """Someone on foot in the part of the road vehicles use, with traffic bearing down."""
    out = []
    for k in tracks:
        if k.cls != "person" or scene.tree is None or k.quality < 0.35:
            continue
        risky = []
        for j in range(0, len(k), 3):
            near = scene.tree.query_ball_point(k.xy[j], 1.2)
            if len(set(scene.owner[near])) < 2:
                continue
            for i, jj in scene.now.get(int(round(k.t[j] / DT)), ()):
                o = scene.vehicles[i]
                rel = k.xy[j] - o.xy[jj]
                v = o.vel[jj]
                sp = np.hypot(*v)
                ahead = rel @ v / (sp + 1e-6)
                if sp > 3.5 and 0 < ahead < min(3.0 * sp, 22) and abs(rel @ np.array([-v[1], v[0]]) / sp) < 1.7:
                    risky.append((j, ahead / sp, o.id, o.cls))
                    break
        if len(risky) >= 4 and min(r[1] for r in risky) < 2.0:
            j, ttc, oid, ocls = min(risky, key=lambda r: r[1])
            sure = float(np.clip(0.4 + 0.08 * len(risky) + 0.25 * (1 - ttc / 3), 0, 0.95))
            out.append(dict(
                type="person_on_road", track=k.id, other=oid, cls="person", other_cls=ocls, start=float(k.t[risky[0][0]]),
                end=float(k.t[risky[-1][0]]), peak=float(k.t[j]), confidence=sure, ttc=float(ttc),
                judges={"rules": round(sure, 3)}, features=None,
            ))  # fmt: skip
    return out


def find(tracks: list[Track], ensemble: Ensemble, limit_kmh: float | None = None):
    """Everything at once. Returns incidents sorted by time, plus the scene for reuse."""
    scene = Scene(tracks)
    F, S, where = collect(scene, tracks)
    v = ensemble.judge(F, S, limit_kmh, scene.straight)
    events = from_windows(where, F, v, ensemble.threshold) if where else []
    events += near_misses(tracks) + people_on_road(scene, tracks)
    events.sort(key=lambda e: e["start"])
    return events, scene
