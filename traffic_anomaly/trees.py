"""Run tree ensembles with nothing but numpy.

Pickled scikit-learn models break when the library version changes (version 1 of this
project shipped two such files). We store the trees as plain arrays in one .npz, which
loads anywhere and cannot execute code.
"""

from __future__ import annotations

import numpy as np


def pack(trees, leaf_values) -> dict:
    """Flatten sklearn trees into five arrays, all trees end to end."""
    feat, thr, left, right, val, root = [], [], [], [], [], []
    base = 0
    for tree, v in zip(trees, leaf_values):
        n = tree.node_count
        me = np.arange(n)
        leaf = tree.children_left == -1
        root.append(base)
        feat.append(np.where(leaf, 0, tree.feature))
        thr.append(np.where(leaf, np.inf, tree.threshold))
        left.append(np.where(leaf, me, tree.children_left) + base)
        right.append(np.where(leaf, me, tree.children_right) + base)
        val.append(v)
        base += n
    return dict(
        feat=np.concatenate(feat).astype(np.int16), thr=np.concatenate(thr).astype(np.float32),
        left=np.concatenate(left).astype(np.int32), right=np.concatenate(right).astype(np.int32),
        val=np.concatenate(val).astype(np.float32), root=np.array(root, np.int32),
        depth=np.array(max(t.max_depth for t in trees)),
    )  # fmt: skip


def run(p: dict, X: np.ndarray) -> np.ndarray:
    """Average leaf value over all trees."""
    X = np.asarray(X, np.float32)
    out = []
    for part in np.array_split(X, max(1, len(X) // 2000)):
        node = np.tile(p["root"], (len(part), 1))
        rows = np.arange(len(part))[:, None]
        for _ in range(int(p["depth"])):
            go_left = part[rows, p["feat"][node]] <= p["thr"][node]
            node = np.where(go_left, p["left"][node], p["right"][node])
        out.append(p["val"][node].mean(1))
    return np.concatenate(out)


def path_length(n):
    """Expected depth of an unsuccessful search in a tree of n points (Liu et al., 2008)."""
    n = np.asarray(n, float)
    h = np.log(np.maximum(n - 1, 1)) + 0.5772156649
    return np.where(n > 2, 2 * h - 2 * (n - 1) / np.maximum(n, 1), np.where(n == 2, 1.0, 0.0))
