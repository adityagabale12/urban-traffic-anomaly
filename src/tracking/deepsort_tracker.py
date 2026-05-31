"""
src/tracking/deepsort_tracker.py
=================================
DeepSORT multi-object tracker wrapper.

Responsibilities:
  - Maintain consistent track IDs across frames via Kalman filter + Re-ID
  - Associate YOLO detections with existing tracks
  - Provide per-track trajectory history for feature extraction
  - Handle track lifecycle: tentative -> confirmed -> deleted
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

# ── Soft import: DeepSORT optional at import time ────────────────────────────
_DeepSort = None
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort as _DeepSort
except ImportError:
    logger.warning("deep-sort-realtime not installed. DeepSORTTracker will raise at runtime.")


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class Track:
    """
    A single confirmed object track at a given frame.

    Attributes:
        track_id:   Unique integer ID assigned by DeepSORT.
        bbox:       [x1, y1, x2, y2] in pixels.
        class_id:   Object class (COCO ID).
        class_name: Human-readable class label.
        confidence: Detection confidence at this frame.
        frame_idx:  Video frame index.
    """
    track_id: int
    bbox: List[float]
    class_id: int
    class_name: str
    confidence: float
    frame_idx: int

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Bottom-center: stable ground-plane reference for vehicles."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))

    def to_dict(self) -> dict:
        cx, cy = self.center
        return {
            "track_id": self.track_id,
            "frame_idx": self.frame_idx,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "x1": self.bbox[0], "y1": self.bbox[1],
            "x2": self.bbox[2], "y2": self.bbox[3],
            "cx": cx, "cy": cy,
            "width": self.width, "height": self.height,
        }


# ── Tracker ───────────────────────────────────────────────────────────────────

class DeepSORTTracker:
    """
    Wraps deep-sort-realtime with trajectory history management.

    Key design:
      - Stores last N (cx, cy) positions per track in a bounded deque.
      - Confirmed tracks only (tentative tracks are too noisy).
      - Provides trajectory list for velocity/direction computation.

    Args:
        max_age:              Frames to keep a track alive without a detection.
        min_hits:             Minimum detections before confirming a track.
        iou_threshold:        IoU for detection-track matching.
        max_cosine_distance:  Re-ID appearance similarity threshold.
        nn_budget:            Max appearance descriptors per class.
        embedder:             Feature extractor: "mobilenet" or "torchreid".
        track_history_len:    Max trajectory points stored per track.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        max_cosine_distance: float = 0.4,
        nn_budget: int = 100,
        embedder: str = "mobilenet",
        track_history_len: int = 30,
    ) -> None:
        if _DeepSort is None:
            raise ImportError(
                "deep-sort-realtime is required. Install: pip install deep-sort-realtime"
            )

        self.track_history_len = track_history_len

        logger.info("Initializing DeepSORT | embedder={}", embedder)
        self._tracker = _DeepSort(
            max_age=max_age,
            n_init=min_hits,
            max_iou_distance=1.0 - iou_threshold,
            max_cosine_distance=max_cosine_distance,
            nn_budget=nn_budget,
            embedder=embedder,
            half=False,
        )

        # track_id -> deque of (cx, cy)
        self._history: Dict[int, Deque[Tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=track_history_len)
        )
        # track_id -> (class_id, class_name)  — persisted across frames
        self._track_classes: Dict[int, Tuple[int, str]] = {}
        self._frame_count = 0
        logger.success("DeepSORT tracker ready.")

    def update(
        self,
        detections: List,          # List[Detection] — typed loosely to avoid circular import
        frame: np.ndarray,
    ) -> List[Track]:
        """
        Feed detections for the current frame and get updated confirmed tracks.

        Args:
            detections: List of Detection objects from YOLODetector.detect().
            frame:      Current BGR frame (used by appearance embedder).

        Returns:
            List of confirmed Track objects for this frame.
        """
        self._frame_count += 1

        # Format for DeepSORT: list of ([x, y, w, h], confidence, class_name)
        ds_inputs = [
            (det.to_tlwh(), det.confidence, det.class_name)
            for det in detections
        ]

        raw_tracks = self._tracker.update_tracks(ds_inputs, frame=frame)

        confirmed: List[Track] = []
        for raw in raw_tracks:
            if not raw.is_confirmed():
                continue

            track_id = int(raw.track_id)   # DeepSORT returns str; cast to int everywhere
            ltrb = raw.to_ltrb()   # [x1, y1, x2, y2]

            # Recover class — DeepSORT can drop it on re-association
            det_class_name = raw.det_class or ""
            confidence = float(raw.det_conf) if raw.det_conf else 0.0

            # Match class_id from detections list by class name
            matched = next(
                (d for d in detections if d.class_name == det_class_name), None
            )
            if matched:
                class_id, class_name = matched.class_id, matched.class_name
                self._track_classes[track_id] = (class_id, class_name)
            elif track_id in self._track_classes:
                class_id, class_name = self._track_classes[track_id]
            else:
                class_id, class_name = 0, det_class_name or "unknown"

            track = Track(
                track_id=track_id,
                bbox=ltrb,
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                frame_idx=self._frame_count,
            )
            self._history[track_id].append(track.center)
            confirmed.append(track)

        logger.debug("Frame #{} | confirmed_tracks={}", self._frame_count, len(confirmed))
        return confirmed

    def get_history(self, track_id: int) -> List[Tuple[float, float]]:
        """Return ordered list of (cx, cy) positions for a track."""
        return list(self._history.get(track_id, []))

    def get_all_history(self) -> Dict[int, List[Tuple[float, float]]]:
        """Return trajectory history for ALL active tracks."""
        return {tid: list(pts) for tid, pts in self._history.items()}

    def reset(self) -> None:
        """Reset tracker state between videos."""
        self._history.clear()
        self._track_classes.clear()
        self._frame_count = 0
        logger.info("DeepSORT tracker reset.")

    @classmethod
    def from_config(cls, config: dict) -> "DeepSORTTracker":
        """Factory: build tracker from full pipeline config dict."""
        t = config.get("tracking", {})
        v = config.get("video", {})
        return cls(
            max_age=t.get("max_age", 30),
            min_hits=t.get("min_hits", 3),
            iou_threshold=t.get("iou_threshold", 0.3),
            max_cosine_distance=t.get("max_cosine_distance", 0.4),
            nn_budget=t.get("nn_budget", 100),
            embedder=t.get("embedder", "mobilenet"),
            track_history_len=v.get("track_history_len", 30),
        )
