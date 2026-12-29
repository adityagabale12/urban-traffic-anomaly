"""Train every judge, fit the referee, export. Run: python training/train.py

Needs requirements-train.txt (PyTorch and scikit-learn). The app itself needs neither.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from data import load, scenes
from scipy.optimize import minimize
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score

from traffic_anomaly import rules, trees
from traffic_anomaly.features import CHANNELS, NAMES
from traffic_anomaly.incidents import from_windows
from traffic_anomaly.models import JUDGES, Ensemble, _calibrate, evidence
from traffic_anomaly.schema import LEARNED


def quantiles(raw):
    q = np.r_[np.linspace(0, 0.99, 100), 1 - np.geomspace(1e-2, 1e-4, 40)[1:]]
    x = np.quantile(raw, q)
    # beyond the largest normal value ever seen, keep rising to the top of the scale
    return np.stack([np.r_[x, x[-1] * 1.5 + 1e-6], np.r_[q, 1.0]])


def train_sequence(S, folder, epochs=14, seed=0):
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class Redraw(nn.Module):
        """Squeeze 3.2 s of motion into 10 numbers and draw it back."""

        def __init__(self, c=len(CHANNELS), h=40, z=10, n=32):
            super().__init__()
            self.enc = nn.GRU(c, h, batch_first=True)
            self.down, self.up = nn.Linear(h, z), nn.Linear(z, h)
            self.pos = nn.Parameter(torch.randn(1, n, 8) * 0.1)
            self.dec = nn.GRU(h + 8, h, batch_first=True)
            self.out = nn.Linear(h, c)

        def forward(self, x):
            _, h = self.enc(x)
            code = self.down(h[0])
            z = torch.tanh(self.up(code)).unsqueeze(1).expand(-1, 32, -1)
            y, _ = self.dec(torch.cat([z, self.pos.expand(x.shape[0], -1, -1)], 2))
            return self.out(y), code

    mean, std = S.mean((0, 1)), S.std((0, 1)) + 1e-3
    pick = np.random.default_rng(seed).permutation(len(S))[:120_000]
    X = torch.tensor((S[pick] - mean) / std)
    cut = int(len(X) * 0.92)
    perm = torch.randperm(len(X))
    tr, va = X[perm[:cut]], X[perm[cut:]]
    net = Redraw()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=epochs * (len(tr) // 256 + 1))
    curve = []
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for idx in torch.randperm(len(tr)).split(256):
            loss = nn.functional.smooth_l1_loss(net(tr[idx])[0], tr[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            v = nn.functional.smooth_l1_loss(net(va)[0], va).item()
        curve.append([round(tot / len(tr), 5), round(v, 5)])
        print(f"  epoch {ep + 1:2d}  train {tot / len(tr):.4f}  held-out {v:.4f}", flush=True)
    with torch.no_grad():
        y, code = net(va)
        err = ((y - va) ** 2).mean((0, 1)).numpy()
        code = code.numpy()
    torch.onnx.export(
        net, (X[:4],), str(folder / "sequence.onnx"), input_names=["x"], output_names=["y", "code"],
        dynamic_axes={"x": {0: "n"}, "y": {0: "n"}, "code": {0: "n"}}, dynamo=False, opset_version=17,
    )  # fmt: skip
    inv = np.linalg.inv(np.cov(code.T) + 1e-4 * np.eye(code.shape[1]))
    return mean, std, 1.0 / (err + 1e-3) / len(err), code.mean(0), inv, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=360)
    ap.add_argument("--tune", type=int, default=120)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "models"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    print("Simulating training traffic...", flush=True)
    F, S, y = load("train", args.scenes)
    Ft, St, yt = load("tune", args.tune)
    counts = {n: int((y == i).sum()) for i, n in enumerate(LEARNED)}
    print(f"  {len(y)} windows {counts} in {time.time() - t0:.0f}s", flush=True)

    ok = y == 0
    print("Isolation Forest on normal motion...", flush=True)
    iso = IsolationForest(n_estimators=300, max_samples=512, random_state=0, n_jobs=-1).fit(F[ok])
    ts = [e.tree_ for e in iso.estimators_]
    depth_vals = []
    for t in ts:  # value of a leaf = its depth + correction for the points left in it
        d = np.zeros(t.node_count)
        for i in range(t.node_count):
            if t.children_left[i] != -1:
                d[t.children_left[i]] = d[t.children_right[i]] = d[i] + 1
        depth_vals.append((d + trees.path_length(t.n_node_samples))[:, None])
    iso_p, iso_c = trees.pack(ts, depth_vals), float(trees.path_length(512))

    print("Random Forest on labelled incidents...", flush=True)
    rf = RandomForestClassifier(n_estimators=160, min_samples_leaf=6, max_depth=14, class_weight="balanced_subsample", n_jobs=-1, random_state=0).fit(F, y)
    rf_p = trees.pack([e.tree_ for e in rf.estimators_], [e.tree_.value[:, 0] / e.tree_.value[:, 0].sum(1, keepdims=True) for e in rf.estimators_])
    assert np.allclose(trees.run(rf_p, Ft[:500]), rf.predict_proba(Ft[:500]), atol=2e-3)

    print("GRU autoencoder on normal motion...", flush=True)
    mean, std, weight, code_mean, code_inv, curve = train_sequence(S[ok], out)

    # calibrate raw anomaly scores on normal tuning windows, then fit the referee
    np.savez(out / "ensemble.npz", iso_table=np.zeros((2, 2)), seq_table=np.zeros((2, 2)), seq_mean=mean, seq_std=std, seq_weight=weight, code_mean=code_mean,
             code_inv=code_inv, fuse_coef=np.ones(4), fuse_bias=0.0, **{f"rf_{k}": v for k, v in rf_p.items()}, **{f"iso_{k}": v for k, v in iso_p.items()})  # fmt: skip
    (out / "ensemble.json").write_text(json.dumps(dict(threshold=0.5, iso_c=iso_c)))
    raw = Ensemble(out)
    i_raw, s_raw = 2.0 ** (-trees.run(iso_p, Ft)[:, 0] / iso_c), raw.sequence_error(St)
    half = np.arange(len(yt)) % 2 == 0  # one half sets the scales, the other fits the referee
    iso_t, seq_t = quantiles(i_raw[half & (yt == 0)]), quantiles(s_raw[half & (yt == 0)])
    J = np.c_[rules.score(Ft).max(1), _calibrate(i_raw, iso_t), _calibrate(s_raw, seq_t), 1 - trees.run(rf_p, Ft)[:, 0]]
    print("  tuning AP:", {n: round(average_precision_score(yt[~half] > 0, J[~half, j]), 3) for j, n in enumerate(JUDGES)}, flush=True)

    # Blindfold: score each incident with a classifier that never met its type. Without
    # this the referee learns to follow the classifier and ignores the novelty judges.
    print("Referee, partly blindfolded...", flush=True)
    rng = np.random.default_rng(0)
    B, blind = J[~half].copy(), np.zeros((~half).sum(), bool)
    for i in range(1, len(LEARNED)):
        m = (y != i) & ((y > 0) | (rng.random(len(y)) < 0.2))
        part = RandomForestClassifier(n_estimators=60, min_samples_leaf=6, max_depth=14, class_weight="balanced_subsample", n_jobs=-1, random_state=0).fit(F[m], y[m])
        t = yt[~half] == i
        B[t, 3] = 1 - part.predict_proba(Ft[~half][t])[:, 0]
        blind |= t
    even = np.array([0.0] + [1 / max((yt[~half] == i).sum(), 1) for i in range(1, len(LEARNED))])
    even /= even[1:].mean()  # every type counts the same here, however common it is
    X = evidence(np.r_[J[~half], B[blind]])
    target = np.r_[yt[~half] > 0, np.ones(blind.sum(), bool)].astype(float)
    weight_row = np.r_[np.where(yt[~half] > 0, 2.0, 1.0), 0.5 * even[yt[~half][blind]]]

    def loss(p):  # logistic loss with weights kept at or above zero: no judge can count against an alarm
        q = X @ p[:4] + p[4]
        g = weight_row * (1 / (1 + np.exp(-q)) - target)
        return (weight_row * np.logaddexp(0, np.where(target > 0, -q, q))).sum() + 0.5 * (p[:4] ** 2).sum(), np.r_[X.T @ g + p[:4], g.sum()]

    best_fit = minimize(loss, np.r_[np.ones(4), -4.0], jac=True, bounds=[(0, None)] * 4 + [(None, None)], method="L-BFGS-B")
    coef, bias = best_fit.x[:4], best_fit.x[4]
    print("  trust:", dict(zip(JUDGES, coef.round(2).tolist())), flush=True)

    np.savez_compressed(
        out / "ensemble.npz", iso_table=iso_t, seq_table=seq_t, seq_mean=mean, seq_std=std, seq_weight=weight,
        code_mean=code_mean, code_inv=code_inv, fuse_coef=coef, fuse_bias=bias, **{f"rf_{k}": v for k, v in rf_p.items()}, **{f"iso_{k}": v for k, v in iso_p.items()},
    )  # fmt: skip
    imp = sorted(zip(NAMES, rf.feature_importances_.round(4).tolist()), key=lambda r: -r[1])
    meta = dict(threshold=0.5, iso_c=iso_c, trust=dict(zip(JUDGES, coef.round(3).tolist())), windows=counts,
                train_scenes=args.scenes, tune_scenes=args.tune, gru_curve=curve, importance=imp)  # fmt: skip
    (out / "ensemble.json").write_text(json.dumps(meta, indent=1))

    # pick the alarm threshold on whole incidents, not windows, using tuning scenes
    from evaluate import score_events

    ens = Ensemble(out)
    cache = []
    for w, Fw, Sw, where in scenes("tune", args.tune):
        cache.append((w, where, Fw, ens.judge(Fw, Sw, straight=w.straight)))
    best = (0, 0.5)
    for th in np.r_[np.arange(0.4, 0.9, 0.05), 0.9, 0.93, 0.95, 0.97, 0.98]:
        r = score_events([(w, from_windows(where, Fw, v, th)) for w, where, Fw, v in cache])
        print(f"  threshold {th:.2f}  precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}", flush=True)
        # a tool that cries wolf gets switched off, so precision comes first
        best = max(best, (r["f1"] - max(0.88 - r["precision"], 0), float(th)))
    meta["threshold"] = round(best[1], 2)
    (out / "ensemble.json").write_text(json.dumps(meta, indent=1))
    print(f"Done in {time.time() - t0:.0f}s, threshold {meta['threshold']}")


if __name__ == "__main__":
    main()
