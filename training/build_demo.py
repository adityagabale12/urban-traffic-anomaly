"""Rebuild the reference recordings in web/demo and the time-space diagram on the front page.

    python training/build_demo.py path/to/street.mp4

The street clip is input_video.mp4 from github.com/ahmetozlu/vehicle_counting_tensorflow
(MIT licence). Needs ffmpeg, and Playwright for the simulated example.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from stage import background, read_all, stage  # noqa: E402

from traffic_anomaly import incidents, video  # noqa: E402
from traffic_anomaly.analyse import Engine, snapshots  # noqa: E402
from traffic_anomaly.geometry import Ground  # noqa: E402
from traffic_anomaly.schema import SIZE  # noqa: E402
from traffic_anomaly.simulate import simulate  # noqa: E402

DEMO = ROOT / "web" / "demo"
CREDIT = "Street footage: Ahmet Özlü, vehicle_counting_tensorflow, MIT licence."


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def h264(src, dst, extra=()):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), *extra, "-an", "-c:v", "libx264", "-crf", "24", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-g", "24", str(dst)], check=True)  # fmt: skip


def entry(cid, r, place, filmed, note, about, credit):
    kinds: dict = {}
    for e in r["incidents"]:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    return dict(id=cid, place=place, filmed=filmed, status="done", progress=1, seconds=r["clip"]["seconds"], level=r["level"], headline=r["headline"],
                limit_kmh=r["limit"], kinds=kinds, vehicles=sum(v for k, v in r["counts"].items() if k != "person"), sample=1, demo=True, video="video.mp4", note=note, about=about, credit=credit)  # fmt: skip


def junction_data(eng, seed, inc, seconds=50, rate=0.5):
    """Noisy tracks go through the real engine. The picture uses the clean paths."""
    w = simulate("cross", seconds, rate, inc, seed, 1.0)
    found, _ = incidents.find(w.tracks, eng.ensemble)
    back = {}
    for tid, aid in w.agent_of.items():
        back.setdefault(aid, []).append(tid)
    tracks = []
    for aid, (cls, t, xy) in w.clean.items():
        d = np.gradient(xy, axis=0)
        sp = np.hypot(*d.T)
        ang = np.zeros(len(d))
        last = np.arctan2(*(xy[-1] - xy[0])[::-1])
        for i in np.r_[np.arange(len(d))[::-1], np.arange(len(d))]:  # stopped vehicles keep their nose where it was
            if sp[i] > 0.05:
                last = np.arctan2(d[i, 1], d[i, 0])
            ang[i] = last
        p = np.c_[xy, ang][::2].round(2)
        tracks.append(dict(id=aid, cls=cls, t0=int(round(t[0] * 5)), p=p.ravel().tolist()))
    ev = [dict(type=e["type"], track=w.agent_of[e["track"]], start=round(e["start"], 1), end=round(e["end"] + 0.4, 1)) for e in found]
    s = w.shape
    out = dict(seconds=seconds, road=dict(lane=s["lane"], lanes=int(s["lanes"]), box=s["box"]), signal={k: s[k] for k in ("green", "gap", "arms", "offset")}, tracks=tracks, events=ev)  # fmt: skip
    return out, w, found


def diagram(eng, seed, seconds=150):
    """One approach of a signalised junction as distance against time, flagged by the real engine."""
    w = simulate("cross", seconds, 0.62, ("wrong_way", "wrong_way", "stalled", "speeding", "speeding", "weaving"), seed, 1.0)
    found, _ = incidents.find(w.tracks, eng.ensemble)
    s, L = w.shape, 58.0
    half, stop, one = s["lane"] * s["lanes"], L - s["box"] - 1.5, s["green"] + s["gap"]
    keep = []
    for aid, (cls, t, xy) in w.clean.items():
        on = (xy[:, 1] > -0.5) & (xy[:, 1] < half + 1.2)
        near = on & (xy[:, 0] < -s["box"])
        if cls != "person" and near.sum() > 15:
            i = np.flatnonzero(on)
            sl = slice(i[0], i[-1] + 1)
            keep.append(dict(id=aid, t0=round(float(t[sl][0]), 1), p=(xy[sl, 0] + L)[::4].round(1).tolist()))
    ids = {k["id"] for k in keep}
    ev = {w.agent_of[e["track"]]: e["type"] for e in found if e["type"] in ("wrong_way", "stalled", "speeding", "weaving")}
    red, cyc = [], one * s["arms"]
    for n in range(int((seconds + s["offset"]) // cyc) + 2):
        a, b = n * cyc + s["green"] - s["offset"], (n + 1) * cyc - s["offset"]
        if b > 0 and a < seconds:
            red.append([round(max(a, 0), 1), round(b, 1)])
    return dict(seconds=seconds, length=2 * L, stop=round(stop, 1), dt=0.4, red=red, tracks=keep, events=[dict(track=a, type=t) for a, t in ev.items() if a in ids])


def film(data, path, w=1280, h=720, fps=15, metres=84):
    """Record the plan view as a video. The overlay is drawn by the player, not baked in."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from playwright.sync_api import sync_playwright

    class Quiet(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(ROOT / "training"), **k)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        pg = b.new_page(viewport=dict(width=w, height=h))
        pg.goto(f"http://127.0.0.1:{srv.server_port}/schematic.js")
        pg.set_content(f"<body style='margin:0'><canvas width='{w}' height='{h}'></canvas></body>")
        pg.evaluate("async ([d, m]) => { const { Schematic } = await import('/schematic.js'); window.k = new Schematic(document.querySelector('canvas'), d, m); }", [data, metres])
        pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264",
                                 "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-g", "15", str(path)], stdin=subprocess.PIPE)  # fmt: skip
        for i in range(int(data["seconds"] * fps)):
            raw = pg.evaluate("(t) => { k.draw(t); return document.querySelector('canvas').toDataURL('image/jpeg', 0.93).split(',')[1]; }", i / fps)
            import base64

            pipe.stdin.write(base64.b64decode(raw))
        pipe.stdin.close()
        pipe.wait()
        k = pg.evaluate("k.k")
        b.close()
    srv.shutdown()
    return k


def sim_check(eng, cid, data, w, seconds):
    out = DEMO / cid
    out.mkdir(parents=True, exist_ok=True)
    k = film(data, out / "video.mp4")
    W, H = 1280, 720
    to_px = lambda xy: np.c_[W / 2 + xy[:, 0] * k, H / 2 - xy[:, 1] * k]  # noqa: E731
    obs, tracks = [], []
    for t in w.tracks:
        cls, tc, xy = w.clean[w.agent_of[t.id]]
        px = to_px(np.c_[np.interp(t.t, tc, xy[:, 0]), np.interp(t.t, tc, xy[:, 1])])
        d = np.abs(np.gradient(px, axis=0)) + 1e-3
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        u[np.hypot(*d.T) < 0.6] = np.nan
        for a in range(2):
            m = np.isnan(u[:, a])
            u[m, a] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), u[~m, a]) if (~m).any() else 0.7
        L, Wd = np.array(SIZE[cls]) * k
        hx, hy = (u[:, 0] * L + u[:, 1] * Wd) / 2, (u[:, 1] * L + u[:, 0] * Wd) / 2
        box = np.c_[px[:, 0] - hx, px[:, 1] - hy, px[:, 0] + hx, px[:, 1] + hy]
        inside = (box[:, 2] > 4) & (box[:, 0] < W - 4) & (box[:, 3] > 4) & (box[:, 1] < H - 4)
        if inside.sum() < 12:
            continue
        obs.append(video.Observation(t.id, t.cls, t.t, box.clip([0, 0, 0, 0], [W, H, W, H]), np.ones(len(t))))
        tracks.append(t)
    clip = video.Clip("", W, H, 15.0, int(seconds * 15), float(seconds))
    r = eng.report(tracks, obs, clip, Ground(np.eye(3), "marked"), 0.0, 50)
    return r


def main():
    street = Path(sys.argv[1])
    eng = Engine()
    if DEMO.exists():
        shutil.rmtree(DEMO)
    checks = []

    frames = read_all(street)
    r0, (clip, obs, _) = eng.run(street, limit=50)
    by = {o.id: o for o in obs}
    tmp = ROOT / "data" / "samples"
    tmp.mkdir(parents=True, exist_ok=True)
    raw = tmp / "raw.mp4"
    stage(frames, clip.fps, background(frames), [(by[4], "wrong_way", 12.0), (by[11], "stalled", 22.5)], raw, caption="Edited recording: two events were staged")
    h264(raw, tmp / "street-staged.mp4")
    raw.unlink()
    r1, _ = eng.run(tmp / "street-staged.mp4", limit=50)
    for cid, r, src, note, filmed, about in (
        ("street-staged", r1, tmp / "street-staged.mp4", "Real footage, two staged events", "",
         "Two events were staged in this real recording. One vehicle's motion is replayed backwards and another is braked to a stop. Neither the type nor the time was given to the system."),
        ("street-normal", r0, street, "Real footage, unaltered", "", "The same recording without alteration, as a negative control."),
    ):  # fmt: skip
        out = DEMO / cid
        out.mkdir(parents=True, exist_ok=True)
        h264(src, out / "video.mp4")
        snapshots(src, r, out / "shots")
        cv2.imwrite(str(out / "frame.jpg"), video.first_frame(src, 6.0), [cv2.IMWRITE_JPEG_QUALITY, 84])
        dump(out / "result.json", r)
        checks.append(entry(cid, r, "Residential street, roadside camera", filmed, note, about, CREDIT))

    data, w, _ = junction_data(eng, 41, ("wrong_way", "stalled", "red_jump", "weaving", "red_jump", "speeding"), 60, 0.5)
    r2 = sim_check(eng, "junction-sim", data, w, 60)
    out = DEMO / "junction-sim"
    snapshots(out / "video.mp4", r2, out / "shots")
    cv2.imwrite(str(out / "frame.jpg"), video.first_frame(out / "video.mp4", 14.0), [cv2.IMWRITE_JPEG_QUALITY, 84])
    dump(out / "result.json", r2)
    checks.insert(1, entry("junction-sim", r2, "Simulated four-arm signalised junction", "", "Simulation, plan view",
                           "Mixed traffic from the simulator described in Methods, with injected events including red-light violations. The system received only degraded positions, as a real detector would supply.", ""))  # fmt: skip
    front = diagram(eng, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    dump(DEMO / "diagram.json", front)
    dump(DEMO / "checks.json", checks)
    models = ROOT / "models"
    ex = {n: json.loads((models / f"{n}.json").read_text()) if (models / f"{n}.json").exists() else None for n in ("evaluation", "staged", "ensemble", "speed")}
    dump(DEMO / "exam.json", dict(ex, feedback=[]))
    for c in checks:
        print(c["id"], "|", c["headline"])
    print("front page:", front["events"])


if __name__ == "__main__":
    main()
