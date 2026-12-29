"""One call from footage to a result the app can show."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import geometry, incidents, insights, video, words
from .detector import Detector
from .models import Ensemble
from .rules import I
from .schema import DT, HZ, TWO_WHEELERS, Track

MODELS = Path(__file__).resolve().parents[1] / "models"


class Engine:
    """Loads the models once and keeps them warm."""

    def __init__(self, models: str | Path = MODELS):
        self.detector = Detector(Path(models) / "yolov8n.onnx")
        self.ensemble = Ensemble(models)

    def run(self, path, limit=None, marks=None, progress: Callable[[float], None] | None = None):
        clip, obs, shake = video.watch(path, self.detector, progress=progress)
        return self.explain(clip, obs, shake, limit, marks), (clip, obs, shake)

    def explain(self, clip, obs, shake, limit=None, marks=None) -> dict:
        """Everything after detection. Quick, so changing the road marks is instant."""
        if marks:
            ground = geometry.from_marked(marks["corners"], marks["width"], marks["length"])
        else:
            ground = video.calibrate(obs, clip)
        return self.report(video.to_tracks(obs, ground, clip), obs, clip, ground, shake, limit, marks)

    def report(self, tracks, obs, clip, ground, shake=0.0, limit=None, marks=None) -> dict:
        """Clean tracks in, everything the result page shows out."""
        insights.mark_parked(tracks)
        events, scene = incidents.find(tracks, self.ensemble, limit)
        by_id = {k.id: k for k in tracks}
        events = [self._finish(e, by_id, scene, limit, ground, clip) for e in events]
        events = _keep(events, by_id, ground, limit)
        moving = [k for k in tracks if k.is_vehicle and not k.parked]
        level, head = words.headline(events, clip.seconds, len(moving))
        speed = insights.speeds(tracks, limit)
        notes = []
        if shake > 1.5:
            notes.append("The camera moves in this video. Speeds and directions can be wrong. A fixed or steady camera works best.")
        if ground.source == "flat":
            notes.append("The camera looks straight down or shows too few vehicles, so distances use one average scale.")
        if clip.seconds < 20:
            notes.append("Short clip. With fewer vehicles to compare against, unusual driving is harder to spot.")
        elif len(moving) < 6:
            notes.append("Very little traffic in view, so there is not much to compare each vehicle against.")
        return dict(
            clip=dict(width=clip.width, height=clip.height, fps=round(clip.fps, 3), seconds=round(clip.seconds, 2)),
            level=level, headline=head, limit=limit, notes=notes,
            road=dict(source=ground.source, marks=marks, shake=round(float(shake), 2), horizon=ground.horizon and round(ground.horizon),
                      height=round(float(ground.H[0, 0] / ground.H[2, 1]), 2) if ground.source == "estimated" else None),
            model=dict(threshold=self.ensemble.threshold, weights=[round(float(c), 2) for c in self.ensemble.coef], bias=round(self.ensemble.bias, 2)),
            counts=video.class_counts([k for k in tracks if not getattr(k, "parked", False)]),
            parked=sum(k.parked for k in tracks),
            incidents=events, flow=insights.traffic_flow(tracks, clip.seconds), speed=speed,
            crossing=insights.crossing(tracks, scene, clip.seconds),
            tracks=_pack(tracks, obs),
        )  # fmt: skip

    @staticmethod
    def _finish(e: dict, by_id, scene, limit, ground, clip) -> dict:
        k: Track = by_id[e["track"]]
        f = e.pop("features", None)
        e.pop("features_at", None)
        j = int(np.abs(k.t - e["peak"]).argmin())
        span = (k.t >= e["start"]) & (k.t <= e["end"])
        kmh = lambda v: int(round(float(v) * 3.6))  # noqa: E731
        facts = dict(speed=kmh(np.median(k.speed[span]) if span.any() else k.speed[j]))
        kind = e["type"]
        if kind == "wrong_way" and f is not None:
            hd = scene.heading[k.id][j]
            near = np.unique(scene.owner[scene.tree.query_ball_point(k.xy[j], 3.0)])
            opp = [i for i in near if scene.vehicles[i].id != k.id and _mean_dir(scene.vehicles[i]) @ hd < -0.5]
            facts.update(others=len(opp), agree=round(float(f[I["agree"]]), 2))
        elif kind == "stalled" and f is not None:
            a, b = np.searchsorted(k.t, [e["start"], e["end"]])
            facts["overtaken"] = scene.overtaken(k, int(a), int(min(b, len(k) - 1)), scene.heading[k.id][min(a, len(k) - 1)])
            facts["cut"] = bool(k.t[-1] > clip.seconds - 1.5 or e["start"] < 1.0)
        elif kind == "speeding" and f is not None:
            top = np.quantile(k.speed[span], 0.75) if span.any() else k.speed.max()
            usual = f[I["speed_max"]] / max(f[I["speed_vs_others"]], 0.1)
            facts.update(speed=kmh(top), usual=kmh(usual), limit=limit)
        elif kind == "hard_brake":
            lo, hi = max(j - 12, 0), min(j + 14, len(k))
            facts.update({"from": kmh(k.speed[lo : j + 3].max()), "to": kmh(k.speed[j:hi].min())})
        elif kind == "weaving" and f is not None:
            facts["swing"] = round(float(f[I["side_swing"]]), 1)
        elif kind in ("near_miss", "person_on_road"):
            facts["ttc"] = max(round(e.pop("ttc"), 1), 0.1)
            if "gap" in e:
                facts["gap"] = round(e.pop("gap"), 1)
                facts["times"] = e.pop("times", 1)
        e["facts"] = facts
        weak = e.get("cls") in (*TWO_WHEELERS, "person") or e.get("other_cls") in (*TWO_WHEELERS, "person")
        e["severity"] = {
            "wrong_way": 3, "near_miss": 3 if weak or facts.get("gap", 1) < 0.5 else 2, "person_on_road": 2,
            "stalled": 2, "speeding": 3 if limit and facts["speed"] > 1.4 * limit else 2, "weaving": 2,
        }.get(kind, 1)  # fmt: skip
        e["title"], e["plain"], e["fix"] = words.title(e), words.plain(e), words.FIX[kind]
        for key in ("start", "end", "peak"):
            e[key] = round(float(np.clip(e[key], 0, clip.seconds)), 2)
        e["confidence"] = round(float(e["confidence"]), 3)
        return e


def _mean_dir(k: Track) -> np.ndarray:
    d = k.xy[-1] - k.xy[0]
    return d / (np.linalg.norm(d) + 1e-6)


def _blur_at(k: Track, t: float, ground) -> float:
    """Metres of road under one pixel where this vehicle was at time t."""
    o = getattr(k, "obs", None)
    if o is None:
        return 0.0
    b = o.box[int(np.abs(o.t - t).argmin())]
    return float(ground.metres_per_pixel([[(b[0] + b[2]) / 2, b[3]]])[0])


def _keep(events, by_id, ground, limit) -> list[dict]:
    """Drop what the camera could not see well enough to accuse anybody of."""
    out = []
    for e in events:
        k = by_id[e["track"]]
        if k.quality < 0.3:
            continue
        if e["type"] == "stalled" and k.parked and e["facts"].get("overtaken", 0) < 2:
            continue  # parked at the kerb the whole time and in nobody's way
        if e["type"] == "hard_brake" and (e["facts"]["from"] - e["facts"]["to"] < 12 or _blur_at(k, e["peak"], ground) > 0.3):
            continue  # braking is judged over half a second, which needs positions good to about 30 cm
        if e["type"] == "speeding" and limit and ground.source != "marked" and e["facts"]["speed"] < 1.25 * limit and e["facts"]["speed"] < 1.45 * e["facts"]["usual"]:
            continue  # an estimated scale can be 20% off (training/speed_accuracy.py), so do not accuse on less than 25%
        out.append(e)
    fast = sorted((e for e in out if e["type"] == "speeding"), key=lambda e: -e["facts"]["speed"])
    if len(fast) > 6:  # a road where everyone speeds is one problem, not sixty
        out = [e for e in out if e["type"] != "speeding"] + fast[:6]
    out.sort(key=lambda e: e["start"])
    for i, e in enumerate(out):
        e["id"] = i + 1
    return out


def _pack(tracks: list[Track], obs) -> list[dict]:
    """Boxes, speeds and road positions at 10 Hz for the player overlay and the map."""
    raw = {o.id: o for o in obs} | {k.id: k.obs for k in tracks if hasattr(k, "obs")}
    out = []
    for k in tracks:
        o = raw[k.id]
        box = np.stack([np.interp(k.t, o.t, o.box[:, i]) for i in range(4)], 1)
        out.append(dict(
            id=k.id, cls=k.cls, tick=int(round(k.t[0] * HZ)), parked=bool(getattr(k, "parked", False)),
            quality=round(k.quality, 2), box=box.round().astype(int).ravel().tolist(),
            speed=np.round(k.speed * 3.6).astype(int).tolist(), map=k.xy[::2].round(1).ravel().tolist(),
        ))  # fmt: skip
    return out


def snapshots(path, result: dict, folder: Path) -> None:
    """One evidence picture per incident, faces of people on foot blurred."""
    folder.mkdir(parents=True, exist_ok=True)
    tr = {k["id"]: k for k in result["tracks"]}
    for e in result["incidents"]:
        frame = video.first_frame(path, e["peak"])
        tick = int(round(e["peak"] * HZ))
        for k in result["tracks"]:
            j = tick - k["tick"]
            if k["cls"] == "person" and 0 <= j < len(k["speed"]):
                _blur_head(frame, k["box"][4 * j : 4 * j + 4])
        main = []
        for tid in (e["track"], e.get("other")):
            k = tr.get(tid)
            if k:
                j = int(np.clip(tick - k["tick"], 0, len(k["speed"]) - 1))
                main.append(k["box"][4 * j : 4 * j + 4])
        cv2.imwrite(str(folder / f"{e['id']}.jpg"), _crop(frame, np.array(main)), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _blur_head(frame, b):
    x1, y1, x2, y2 = (max(int(v), 0) for v in b)
    y2 = y1 + max((y2 - y1) // 4, 4)
    patch = frame[y1:y2, x1:x2]
    if patch.size:
        k = max(3, (min(patch.shape[:2]) // 2) | 1)
        frame[y1:y2, x1:x2] = cv2.blur(cv2.blur(patch, (k, k)), (k, k))


def _crop(frame, boxes):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = *boxes[:, :2].min(0), *boxes[:, 2:].max(0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cw = min(max((x2 - x1) * 2.6, (y2 - y1) * 2.6 * 16 / 9, w * 0.42), w)
    ch = min(cw * 9 / 16, h)
    ox, oy = int(np.clip(cx - cw / 2, 0, w - cw)), int(np.clip(cy - ch / 2, 0, h - ch))
    img = frame[oy : oy + int(ch), ox : ox + int(cw)].copy()
    scale = 960 / img.shape[1]
    img = cv2.resize(img, (960, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
    for b in boxes:
        p, q = (np.array(b[:2]) - (ox, oy)) * scale, (np.array(b[2:]) - (ox, oy)) * scale
        p, q = tuple(int(v) for v in p - 5), tuple(int(v) for v in q + 5)
        cv2.rectangle(img, p, q, (255, 255, 255), 7)
        cv2.rectangle(img, p, q, (35, 32, 200), 3)
    return img


__all__ = ["DT", "Engine", "snapshots"]
