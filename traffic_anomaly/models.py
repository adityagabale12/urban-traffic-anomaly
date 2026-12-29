"""The four judges and the referee.

  rules     hand-written traffic logic
  forest    Isolation Forest trained on normal motion only: "is this rare?"
  sequence  GRU autoencoder trained on normal motion only: "can I redraw this movement?"
  classifier Random Forest trained on simulated incidents: "which incident is this?"
  fusion    logistic regression that learned how far to trust each of them
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import rules, trees
from .schema import LEARNED

JUDGES = ("rules", "forest", "sequence", "classifier")


def _calibrate(raw, table):
    """Raw score -> how unusual among normal windows, 0..1. Stretches the top tail."""
    q = np.interp(raw, table[0], table[1])
    return np.clip(-np.log10(np.maximum(1 - q, 1e-4)) / 4, 0, 1)


def evidence(J: np.ndarray) -> np.ndarray:
    """What the referee hears. The two novelty judges mumble all the time about slightly odd
    but harmless driving, so they are cubed: ignored when mildly surprised, heard when shocked."""
    A = J.copy()
    A[:, 1:3] **= 3
    return A


@dataclass
class Verdict:
    judges: np.ndarray  # (n, 4) scores in JUDGES order
    prob: np.ndarray  # (n,) fused probability that something is wrong
    kinds: np.ndarray  # (n, len(LEARNED)) probability of each type
    weak: np.ndarray | None = None  # raised by a hint, not by proof: shown as "please check"


class Ensemble:
    def __init__(self, folder: str | Path):
        import onnxruntime as ort

        folder = Path(folder)
        z = np.load(folder / "ensemble.npz", allow_pickle=False)
        self.rf = {k[3:]: z[k] for k in z.files if k.startswith("rf_")}
        self.iso = {k[4:]: z[k] for k in z.files if k.startswith("iso_")}
        self.scale = z["seq_mean"], z["seq_std"], z["seq_weight"]
        self.code_mean, self.code_inv = z["code_mean"], z["code_inv"]
        self.iso_table, self.seq_table = z["iso_table"], z["seq_table"]
        self.coef, self.bias = z["fuse_coef"], float(z["fuse_bias"])
        meta = json.loads((folder / "ensemble.json").read_text(encoding="utf-8"))
        self.threshold, self.iso_c = meta["threshold"], meta["iso_c"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.gru = ort.InferenceSession(str(folder / "sequence.onnx"), opts, providers=["CPUExecutionProvider"])

    def sequence_error(self, S: np.ndarray) -> np.ndarray:
        mean, std, weight = self.scale
        x = ((S - mean) / std).astype(np.float32)
        parts = [self.gru.run(None, {"x": p}) for p in np.array_split(x, max(1, len(x) // 512))]
        out, code = (np.concatenate([p[i] for p in parts]) for i in range(2))
        # badly redrawn, or summarised by a code that normal motion never produces
        d = code - self.code_mean
        return (((out - x) ** 2).mean(1) * weight).sum(1) + np.einsum("ij,jk,ik->i", d, self.code_inv, d) / code.shape[1]

    def judge(self, F: np.ndarray, S: np.ndarray, limit_kmh: float | None = None, straight: float = 0.0) -> Verdict:
        if not len(F):
            return Verdict(np.zeros((0, 4)), np.zeros(0), np.zeros((0, len(LEARNED))), np.zeros(0, bool))
        r = rules.score(F, limit_kmh)
        iso = _calibrate(2.0 ** (-trees.run(self.iso, F)[:, 0] / self.iso_c), self.iso_table)
        seq = _calibrate(self.sequence_error(S), self.seq_table)
        rf = trees.run(self.rf, F)
        J = np.c_[r.max(1), iso, seq, 1 - rf[:, 0]]
        prob = 1 / (1 + np.exp(-(evidence(J) @ self.coef + self.bias)))
        certain, look = rules.plain_facts(F, straight)
        weak = look & ~certain & (prob < self.threshold)
        prob = np.where(certain | look, np.maximum(prob, self.threshold + 0.005), prob)
        kinds = rf.copy()
        kinds[:, 1:] += 0.6 * r[:, 1:]  # rules get a say in naming the type
        if limit_kmh:  # above the posted limit is speeding whatever the others do
            prob = np.maximum(prob, r[:, 3] * (F[:, rules.I["speed_mean"]] * 3.6 > 1.15 * limit_kmh))
        return Verdict(J, prob, kinds, weak)
