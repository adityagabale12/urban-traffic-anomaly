"""Exam time. Run: python training/evaluate.py  ->  models/evaluation.json

Two exams: fresh scenes on road layouts the models trained on, and scenes on two
layouts (a T-junction and a curved road) they have never seen. Half of all scenes
contain nothing wrong, because false alarms are what make people stop using a tool.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from data import scenes, window_label
from sklearn.metrics import average_precision_score, roc_auc_score

from traffic_anomaly import rules
from traffic_anomaly import incidents
from traffic_anomaly.incidents import from_windows
from traffic_anomaly.models import JUDGES, Ensemble, Verdict
from traffic_anomaly.schema import LEARNED, SIZE
from traffic_anomaly.simulate import simulate

LEAST = {"hard_brake": 0.5, "stalled": 4.0, "weaving": 2.4, "speeding": 1.8, "wrong_way": 1.8}


def truth_events(w):
    """One truth per vehicle and type, long enough that a person would call it an incident."""
    by = {}
    for e in w.truth:
        if e["type"] in LEAST:
            by.setdefault((e["agent"], e["type"]), []).append(e)
    out = []
    for (agent, kind), parts in by.items():
        long = [p for p in parts if p["end"] - p["start"] >= LEAST[kind]]
        if long:
            out.append(dict(agent=agent, type=kind, parts=parts))
    return out


def score_events(results):
    tp = typed = fp = fn = 0
    minutes = 0.0
    per = {n: dict(found=0, total=0, named=0) for n in LEARNED[1:]}
    wrong = {}
    quiet_fp = quiet_min = 0
    for w, found in results:
        minutes += 1.0
        truths = truth_events(w)
        any_label = {}
        for e in w.truth:
            any_label.setdefault(e["track"], []).append(e)
        used = set()
        for tr in truths:
            hits = [i for i, f in enumerate(found) for p in tr["parts"] if f["track"] == p["track"] and f["start"] < p["end"] + 1 and f["end"] > p["start"] - 1]
            per[tr["type"]]["total"] += 1
            if hits:
                tp += 1
                per[tr["type"]]["found"] += 1
                if any(found[i]["type"] == tr["type"] for i in hits):
                    typed += 1
                    per[tr["type"]]["named"] += 1
                used.update(hits)
            else:
                fn += 1
        false = 0
        for i, f in enumerate(found):
            if i in used:
                continue
            if any(f["start"] < e["end"] + 1.5 and f["end"] > e["start"] - 1.5 for e in any_label.get(f["track"], [])):
                continue  # touches a real incident too short to count as one: neither right nor wrong
            false += 1
            wrong[f["type"]] = wrong.get(f["type"], 0) + 1
        fp += false
        if w.ordinary:
            quiet_fp += false
            quiet_min += 1
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), named_right=typed / max(tp, 1), false_alarms=fp,
                incidents=tp + fn, false_per_quiet_minute=quiet_fp / max(quiet_min, 1), quiet_minutes=quiet_min,
                minutes=minutes, per_type=per, false_types=wrong)  # fmt: skip


def exam(split, n, ens):
    results, Y, Js, Ps, V1, old, confusion = [], [], [], [], [], [], np.zeros((6, 6), int)
    for w, F, S, where in scenes(split, n):
        v = ens.judge(F, S, straight=w.straight)
        y = np.array([window_label(*r) for r in where])
        m = y >= 0
        Y.append(y[m] > 0), Js.append(v.judges[m]), Ps.append(v.prob[m]), V1.append(rules.version_one(F)[m])
        results.append((w, from_windows(where, F, v, ens.threshold)))
        for a, b in zip(y[m][y[m] > 0], v.kinds[m][y[m] > 0].argmax(1)):
            confusion[a, b] += 1
        flag = rules.version_one(F).astype(float)
        old.append((w, from_windows(where, F, Verdict(v.judges, flag, v.kinds), 0.5)))
    Y, Js, Ps, V1 = map(np.concatenate, (Y, Js, Ps, V1))
    judge = {n: dict(ap=average_precision_score(Y, Js[:, j]), auc=roc_auc_score(Y, Js[:, j])) for j, n in enumerate(JUDGES)}
    judge["fusion"] = dict(ap=average_precision_score(Y, Ps), auc=roc_auc_score(Y, Ps))
    return dict(windows=int(len(Y)), abnormal_share=float(Y.mean()), judges=judge, events=score_events(results),
                version_one=score_events(old), confusion=confusion[1:].tolist())  # fmt: skip


def near_miss_exam(n=90):
    """Truth comes from the clean paths of every pair, detection from the noisy tracks.

    A third of the scenes have people jumping the red light, a third have someone
    stepping into traffic, and a third are ordinary.
    """
    caught = real = false = quiet = 0
    extra = [("red_jump",) * 3, ("jaywalk",) * 3, ()]
    for i in range(n):
        w = simulate("cross" if i % 2 else "tee", 60, 0.6, extra[i % 3], 1_800_000 + i, 1.0)
        close, touchy = _close_pairs(w)
        found = {tuple(sorted((w.agent_of[e["track"]], w.agent_of[e["other"]]))) for e in incidents.near_misses(w.tracks, merge=False)}
        real += len(close)
        caught += len(close & found)
        false += len(found - close - touchy)
        quiet += len(found - close - touchy) if i % 3 == 2 else 0
    return dict(real=real, caught=caught, false_alarms=false, minutes=n, false_quiet=quiet, quiet_minutes=n // 3)


def _close_pairs(w):
    """(clearly dangerous pairs, borderline pairs) judged on noise-free motion."""
    clear, touchy = set(), set()
    M = {k: (cls, np.round(t * 10).astype(int), xy, np.gradient(xy, 0.1, axis=0)) for k, (cls, t, xy) in w.clean.items()}
    ids = list(M)
    for x, a in enumerate(ids):
        ca, ta, pa, va = M[a]
        for b in ids[x + 1 :]:
            cb, tb, pb, vb = M[b]
            lo, hi = max(ta[0], tb[0]), min(ta[-1], tb[-1])
            if hi - lo < 5:
                continue
            i, j = slice(lo - ta[0], hi - ta[0] + 1), slice(lo - tb[0], hi - tb[0] + 1)
            if len(pa[i]) != len(pb[j]):
                continue
            dP, dV = pb[j] - pa[i], vb[j] - va[i]
            d = np.linalg.norm(dP, axis=1)
            if d.min() > 6:
                continue
            vv = (dV**2).sum(1) + 1e-6
            tca = -(dP * dV).sum(1) / vv
            miss = np.linalg.norm(dP + dV * tca[:, None], axis=1)
            s1, s2 = np.linalg.norm(va[i], axis=1), np.linalg.norm(vb[j], axis=1)
            cos = (va[i] * vb[j]).sum(1) / (s1 * s2 + 1e-6)
            slow_ok = (s1 > (0.5 if ca == "person" else 1.6)) & (s2 > (0.5 if cb == "person" else 1.6))
            # half-width of both bodies across the line they are closing along
            n = np.c_[-dV[:, 1], dV[:, 0]] / np.sqrt(vv)[:, None]
            body = 0.0
            for (L, W), v, s in ((SIZE[ca], va[i], s1), (SIZE[cb], vb[j], s2)):
                u = v / (s[:, None] + 1e-6)
                body = body + L / 2 * np.abs((n * u).sum(1)) + W / 2 * np.abs(n[:, 0] * u[:, 1] - n[:, 1] * u[:, 0])
            for hits, m, h, reach in ((clear, 0.75, 1.3, 3.0), (touchy, 1.6, 2.2, 6.0)):
                bad = (tca > 0) & (tca < h) & (miss < m * body) & (np.sqrt(vv) > 3.4) & (cos < 0.85) & slow_ok
                if bad.sum() >= (6 if hits is clear else 2) and d.min() < reach:
                    hits.add(tuple(sorted((a, b))))
    return clear, touchy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=160)
    ap.add_argument("--models", default=str(Path(__file__).resolve().parents[1] / "models"))
    args = ap.parse_args()
    ens = Ensemble(args.models)
    t0 = time.time()
    out = dict(threshold=ens.threshold, seen=exam("seen", args.scenes, ens), unseen=exam("unseen", args.scenes, ens), near_miss=near_miss_exam())
    out = json.loads(json.dumps(out), parse_float=lambda s: round(float(s), 4))
    p = Path(args.models, "evaluation.json")
    if p.exists():
        out["novelty"] = json.loads(p.read_text()).get("novelty")
    p.write_text(json.dumps(out, indent=1))
    for s in ("seen", "unseen"):
        r = out[s]
        print(f"\n{s} layouts: {r['windows']} windows, {r['events']['incidents']} incidents in {r['events']['minutes']:.0f} min")
        for n, m in r["judges"].items():
            print(f"  {n:11s} AP {m['ap']:.3f}  AUC {m['auc']:.3f}")
        for n in ("events", "version_one"):
            e = r[n]
            print(f"  {n:11s} precision {e['precision']:.3f} recall {e['recall']:.3f} F1 {e['f1']:.3f} named right {e['named_right']:.3f} false/quiet min {e['false_per_quiet_minute']:.2f}")
        print("  per type", {k: f"{v['found']}/{v['total']} named {v['named']}" for k, v in r["events"]["per_type"].items()}, "false:", r["events"]["false_types"])
    print("near miss", out["near_miss"], f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
