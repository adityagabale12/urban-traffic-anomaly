"""Repack the trained trees and tables for the in-browser engine (web/engine).

    python training/export_browser.py <output folder>

Nothing is retrained or rounded: the same splits and leaf values, in a layout JavaScript can walk.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def trees(z, name):
    feat, thr, left, right, val, root = (z[f"{name}_{k}"] for k in ("feat", "thr", "left", "right", "val", "root"))
    me = np.arange(len(feat))
    leaf = left == me
    assert (left[~leaf] == me[~leaf] + 1).all(), "sklearn stores trees depth first, so left is always the next node"
    rows, where = np.unique(val[leaf], axis=0, return_inverse=True)
    nxt = right.astype(np.uint32).copy()
    nxt[leaf] = where.ravel()
    return dict(feat=np.where(leaf, 255, feat).astype(np.uint8), thr=np.where(leaf, 0, thr).astype(np.float32), next=nxt, root=root.astype(np.uint32), leaf=rows.astype(np.float32)), val.shape[1]


def export(out: Path, models: Path = ROOT / "models"):
    out.mkdir(parents=True, exist_ok=True)
    z, info = np.load(models / "ensemble.npz"), json.loads((models / "ensemble.json").read_text(encoding="utf-8"))
    blob, meta = bytearray(), dict(threshold=info["threshold"], iso_c=info["iso_c"], coef=z["fuse_coef"].tolist(), bias=float(z["fuse_bias"]))
    for k in ("iso_table", "seq_table", "seq_mean", "seq_std", "seq_weight", "code_mean", "code_inv"):
        meta[k] = z[k].astype(float).tolist()
    for name in ("rf", "iso"):
        parts, width = trees(z, name)
        meta[name] = dict(width=width)
        for k, a in parts.items():
            blob += bytes(-len(blob) % 4)
            meta[name][k] = [len(blob), int(a.size)]
            blob += a.tobytes()
    (out / "trees.bin").write_bytes(blob)
    (out / "ensemble.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    return len(blob)


if __name__ == "__main__":
    print(export(Path(sys.argv[1])) / 1e6, "MB")
