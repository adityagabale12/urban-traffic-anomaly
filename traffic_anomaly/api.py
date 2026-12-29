"""The local web app. Everything stays on this computer: no uploads to any cloud."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, video
from .analyse import MODELS, Engine, snapshots
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
MAX_MB, MAX_MINUTES = 700, 15
SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}
log = logging.getLogger("traffic_anomaly")


class Marks(BaseModel):
    corners: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width: float = Field(gt=0.5, le=60)
    length: float = Field(gt=0.5, le=300)


class Adjust(BaseModel):
    limit: float | None = Field(default=None, ge=5, le=160)
    marks: Marks | None = None


class Mark(BaseModel):
    correct: bool | None


def _save_obs(folder: Path, clip, obs, shake):
    """Raw sightings, so changing the road size later takes a second instead of a minute."""
    lens = [len(o.t) for o in obs]
    np.savez_compressed(
        folder / "sightings.npz", ids=[o.id for o in obs], cls=np.array([o.cls for o in obs], dtype="U12"), lens=lens,
        t=np.concatenate([o.t for o in obs]) if obs else np.zeros(0),
        box=np.concatenate([o.box for o in obs]) if obs else np.zeros((0, 4)),
        score=np.concatenate([o.score for o in obs]) if obs else np.zeros(0),
        clip=np.array([clip.width, clip.height, clip.fps, clip.frames, clip.seconds]), shake=shake,
    )  # fmt: skip


def _load_obs(folder: Path):
    z = np.load(folder / "sightings.npz", allow_pickle=False)
    cut = np.cumsum(z["lens"])[:-1].astype(int) if len(z["lens"]) else []
    parts = zip(z["ids"], z["cls"], np.split(z["t"], cut), np.split(z["box"], cut), np.split(z["score"], cut)) if len(z["ids"]) else []
    obs = [video.Observation(int(i), str(c), t, b, s) for i, c, t, b, s in parts]
    w, h, fps, frames, seconds = z["clip"]
    return video.Clip("", int(w), int(h), float(fps), int(frames), float(seconds)), obs, float(z["shake"])


def _playable(path: Path) -> Path:
    """Browsers cannot play every video. If this one is a problem, make a WebM copy."""
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    name = "".join(chr((code >> 8 * i) & 255) for i in range(4)).lower()
    good = path.suffix.lower() in (".mp4", ".mov", ".m4v", ".webm") and name in ("avc1", "h264", "vp80", "vp90", "vp09", "av01")
    if good:
        cap.release()
        return path
    out = path.with_name("play.webm")
    fps, w, h = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(3)), int(cap.get(4))
    s = min(1.0, 1280 / max(w, h))
    size = (int(w * s) // 2 * 2, int(h * s) // 2 * 2)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        vw.write(cv2.resize(f, size) if (w, h) != size else f)
    cap.release()
    vw.release()
    return out


class Worker(threading.Thread):
    """One video at a time, so a laptop stays usable."""

    def __init__(self, store: Store):
        super().__init__(daemon=True)
        self.store, self.jobs, self._engine, self._lock = store, queue.Queue(), None, threading.Lock()

    @property
    def engine(self) -> Engine:
        with self._lock:
            if self._engine is None:
                self._engine = Engine(MODELS)
            return self._engine

    def run(self):
        while True:
            cid = self.jobs.get()
            try:
                self.process(cid)
            except KeyError:
                pass  # deleted while waiting
            except video.VideoError as e:
                self.store.update(cid, status="failed", error=str(e))
            except Exception:
                log.exception("check %s failed", cid)
                self.store.update(cid, status="failed", error="Something went wrong while reading this video. Try converting it to MP4 and adding it again.")

    def process(self, cid: str):
        c = self.store.get(cid)
        folder = self.store.folder(cid)
        path = folder / c["file"]
        self.store.update(cid, status="working", progress=0.01)
        result, (clip, obs, shake) = self.engine.run(path, limit=c["limit_kmh"], progress=lambda p: self.store.update(cid, progress=0.02 + 0.86 * p))
        self.store.update(cid, progress=0.9)
        _save_obs(folder, clip, obs, shake)
        snapshots(path, result, folder / "shots")
        self.store.update(cid, progress=0.94)
        _playable(path)
        cv2.imwrite(str(folder / "frame.jpg"), video.first_frame(path, clip.seconds * 0.3), [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.store.save_result(cid, result)


def create_app(data: str | Path | None = None) -> FastAPI:
    store = Store(data or os.environ.get("TRAFFIC_LAB_DATA") or ROOT / "data")
    worker = Worker(store)

    @asynccontextmanager
    async def life(_):
        worker.start()
        yield

    app = FastAPI(title="Traffic Anomaly Lab", version=__version__, lifespan=life)
    app.state.store, app.state.worker = store, worker

    @app.exception_handler(KeyError)
    async def missing(_, __):
        return JSONResponse({"detail": "That check no longer exists."}, 404)

    @app.exception_handler(video.VideoError)
    async def unreadable(_, exc):
        return JSONResponse({"detail": str(exc)}, 422)

    def finished(cid):
        c = store.get(cid)
        if c["status"] != "done":
            raise HTTPException(409, "This check has not finished yet.")
        return c

    @app.get("/api/checks")
    def checks():
        return store.list()

    @app.post("/api/checks", status_code=201)
    def add(file: UploadFile = File(...), place: str = Form("My road"), filmed: str = Form(""), limit: str = Form("")):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUFFIXES:
            raise HTTPException(422, "Choose a video file: MP4, MOV, AVI, MKV or WebM.")
        try:
            kmh = float(limit) if limit else None
        except ValueError:
            kmh = None
        if kmh is not None and not 5 <= kmh <= 160:
            raise HTTPException(422, "The speed limit should be between 5 and 160 km/h.")
        c = store.create(place.strip()[:80] or "My road", filmed[:32], kmh, suffix)
        path = store.folder(c["id"]) / c["file"]
        size = 0
        try:
            with open(path, "wb") as f:
                while chunk := file.file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_MB << 20:
                        raise HTTPException(413, f"This file is over {MAX_MB} MB. Trim it to the part you care about.")
                    f.write(chunk)
            clip = video.probe(path)
            if clip.seconds > MAX_MINUTES * 60:
                raise HTTPException(413, f"This video is over {MAX_MINUTES} minutes. Trim it to the part you care about.")
        except BaseException:
            store.delete(c["id"])
            raise
        store.update(c["id"], seconds=clip.seconds)
        worker.jobs.put(c["id"])
        return store.get(c["id"])

    @app.get("/api/checks/{cid}")
    def check(cid: str):
        return store.get(cid)

    @app.delete("/api/checks/{cid}", status_code=204)
    def remove(cid: str):
        store.delete(cid)

    @app.get("/api/checks/{cid}/result")
    def result(cid: str):
        finished(cid)
        return store.result(cid)

    @app.post("/api/checks/{cid}/adjust")
    def adjust(cid: str, body: Adjust):
        c = finished(cid)
        folder = store.folder(cid)
        clip, obs, shake = _load_obs(folder)
        marks = body.marks.model_dump() if body.marks else None
        try:
            out = worker.engine.explain(clip, obs, shake, body.limit, marks)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        snapshots(folder / c["file"], out, folder / "shots")
        store.save_result(cid, out)
        return store.result(cid)

    @app.put("/api/checks/{cid}/incidents/{n}")
    def mark(cid: str, n: int, body: Mark):
        store.feedback(cid, n, body.correct)
        return {"ok": True}

    def send(cid, *parts):
        p = store.folder(cid).joinpath(*parts)
        if not p.is_file():
            raise HTTPException(404, "Not found.")
        return FileResponse(p)

    @app.get("/api/checks/{cid}/video")
    def play(cid: str):
        c = store.get(cid)
        return send(cid, "play.webm" if (store.folder(cid) / "play.webm").exists() else c["file"])

    @app.get("/api/checks/{cid}/frame.jpg")
    def frame(cid: str):
        return send(cid, "frame.jpg")

    @app.get("/api/checks/{cid}/shots/{n}.jpg")
    def shot(cid: str, n: int):
        return send(cid, "shots", f"{n}.jpg")

    @app.get("/api/exam")
    def exam():
        out = {}
        for name in ("evaluation", "staged", "ensemble", "speed"):
            p = MODELS / f"{name}.json"
            out[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        out["feedback"] = store.feedback_summary()
        return out

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app
