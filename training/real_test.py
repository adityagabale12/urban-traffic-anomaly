"""Test the whole chain on real pixels: video in, incidents out.

    python training/real_test.py street.mp4 highway.mp4 --quiet a.mp4 b.mp4

For every clip we stage incidents with stage.py on vehicles picked at random, run the
complete system and check whether it found them, on that vehicle, at that time. "copy"
replays a vehicle's own normal motion at another time: it is edited exactly like the
others but nothing is wrong, so any alarm on it means the editing gave us away.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from stage import background, clock, read_all, stage  # noqa: E402

from traffic_anomaly import video  # noqa: E402
from traffic_anomaly.analyse import Engine  # noqa: E402

KINDS = ["wrong_way", "stalled", "speeding", "copy"]


def candidates(obs, clip, ground):
    """Vehicles seen well enough, for long enough, that a person would notice them too."""
    out = []
    for k in video.to_tracks(obs, ground, clip):
        if k.is_vehicle and k.quality > 0.5 and len(k) >= 18 and k.speed.min() > 3:
            m = (k.obs.t >= k.t[0]) & (k.obs.t <= k.t[-1])
            out.append(video.Observation(k.id, k.cls, k.obs.t[m], k.obs.box[m], k.obs.score[m]))
    return out


def expected(o, kind, at, t):
    fn, dur = clock(kind, o.t[1], o.t[-2])
    if not at <= t <= at + dur:
        return None
    s = np.clip(fn(t - at), o.t[0], o.t[-1])
    return np.array([np.interp(s, o.t, o.box[:, i]) for i in range(4)])


def touches(result, e, o, kind, at):
    k = next(k for k in result["tracks"] if k["id"] == e["track"])
    best = 0.0
    for tick in range(int(e["start"] * 10), int(e["end"] * 10) + 1):
        j = tick - k["tick"]
        want = expected(o, kind, at, tick / 10)
        if want is None or not 0 <= j < len(k["speed"]):
            continue
        best = max(best, float(video.iou_matrix(want[None], np.array(k["box"][4 * j : 4 * j + 4], float)[None])[0, 0]))
    return best > 0.35


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--quiet", nargs="*", default=[], help="extra untouched clips for counting false alarms")
    ap.add_argument("--rounds", type=int, default=6)
    a = ap.parse_args()
    eng, rng = Engine(), np.random.default_rng(1)
    per = {k: dict(found=0, named=0, total=0) for k in KINDS}
    false, minutes, extra = [], 0.0, 0
    for path in [*a.clips, *a.quiet]:
        r, (clip, obs, _) = eng.run(path)
        minutes += clip.seconds / 60
        false += [(Path(path).name, e["type"], e["start"], round(e["confidence"], 2)) for e in r["incidents"]]
        print(Path(path).name, "untouched:", [(e["type"], e["start"]) for e in r["incidents"]], flush=True)
        if path in a.quiet:
            continue
        frames, cars = read_all(path), candidates(obs, clip, video.calibrate(obs, clip))
        back = background(frames)
        for n in range(a.rounds):
            jobs, kinds = [], [KINDS[(n + i) % 4] for i in range(2)]
            for o, kind in zip(rng.permutation(np.array(cars, object))[:2], kinds):
                dur = clock(kind, o.t[1], o.t[-2])[1]
                jobs.append((o, kind, float(rng.uniform(1.5, max(clip.seconds - dur - 1, 2)))))
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "s.mp4"
                stage(frames, clip.fps, back, jobs, p)
                r, _ = eng.run(p)
            hit = set()
            for o, kind, at in jobs:
                mine = [e for e in r["incidents"] if touches(r, e, o, kind, at)]
                hit |= {e["id"] for e in mine}
                per[kind]["total"] += 1
                if kind == "copy":
                    ok = not mine
                    per[kind]["named"] += ok
                else:
                    right = {"wrong_way": {"wrong_way"}, "stalled": {"stalled", "hard_brake"}, "speeding": {"speeding"}}[kind]
                    ok = any(e["type"] in right for e in mine)  # an alarm for the wrong reason does not count
                    per[kind]["named"] += any(e["type"] == kind for e in mine)
                per[kind]["found"] += ok
                print(f"  round {n} {kind:9s} car {o.id} at {at:5.1f}s:", "ok" if ok else "MISSED", [(e["type"], e["start"]) for e in mine], flush=True)
            for e in r["incidents"]:
                if e["id"] in hit:
                    continue
                # a vehicle that nearly hits the staged one, or waits for it, is a consequence
                part = any(touches(r, dict(e, track=e["other"]), o, kind, at) for o, kind, at in jobs if e.get("other"))
                extra += not part
                print("     also:", e["type"], e["cls"], e["start"], round(e["confidence"], 2), "with the staged vehicle" if part else "", flush=True)
    n_staged = sum(per[k]["total"] for k in KINDS[:3])
    n_found = sum(per[k]["found"] for k in KINDS[:3])
    summary = (f"{n_staged} incidents were staged in {len(a.clips)} real camera clips by replaying real vehicles backwards, braked to a stop or sped up. "
               f"{n_found} were found. {minutes:.1f} minutes of untouched footage gave {len(false)} false alarm{'s' if len(false) != 1 else ''}.")  # fmt: skip
    out = dict(summary=summary, per_kind=per, false_alarms=false, untouched_minutes=round(minutes, 2), other_alarms_in_staged=extra)
    (ROOT / "models" / "staged.json").write_text(json.dumps(out, indent=1))
    print(summary, "| alarms on uninvolved vehicles in edited clips:", extra)


if __name__ == "__main__":
    main()
