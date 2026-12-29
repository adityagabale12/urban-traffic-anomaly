"""YOLOv8 through ONNX Runtime.

The first version of this project loaded the full PyTorch stack just to run
inference. Exported once to ONNX, the whole app installs in about 450 MB and
needs no GPU libraries.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .schema import COCO


class Detector:
    def __init__(self, model: str | Path, size: int = 640, conf: float = 0.12, iou: float = 0.6):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.net = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        self.size, self.conf, self.iou = size, conf, iou
        self.ids = np.array(list(COCO))

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return boxes (n,4 xyxy pixels), scores (n,) and COCO class ids (n,)."""
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        # pad to a multiple of 32 rather than a full square: a 16:9 frame is ~40% less work
        pw, ph = -nw % 32, -nh % 32
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        out = self.net.run(None, {self.input: blob})[0][0].T  # (anchors, 4 + 80)
        cls_scores = out[:, 4:][:, self.ids]
        best = cls_scores.argmax(1)
        score = cls_scores[np.arange(len(best)), best]
        keep = score > self.conf
        out, best, score = out[keep], best[keep], score[keep]
        if not len(out):
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)

        xywh = out[:, :4]
        tl = xywh[:, :2] - xywh[:, 2:] / 2
        # People and vehicles must not suppress each other (a rider overlaps the bike),
        # but car/truck/bus duplicates of one vehicle should. Two groups are enough.
        is_vehicle = np.isin(self.ids[best], (2, 5, 7))
        shifted = tl + is_vehicle[:, None] * 10_000.0
        rects = np.hstack([shifted, xywh[:, 2:]])
        idx = np.asarray(cv2.dnn.NMSBoxes(rects.tolist(), score.tolist(), self.conf, self.iou)).ravel()
        idx = idx.astype(int)
        boxes = np.hstack([tl, tl + xywh[:, 2:]])[idx] / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        return boxes, score[idx], self.ids[best[idx]]
