"""
src/detection/yolo_detector.py
==============================
YOLOv8-based object detector wrapper.

Responsibilities:
  - Load and cache the YOLO model
  - Run inference on single frames
  - Filter by class IDs and confidence
  - Return normalized detection results
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

# ── Soft import: YOLO is optional at import time; fails only when .detect() is called ──
_YOLO = None
try:
    from ultralytics import YOLO as _YOLO
except ImportError:
    logger.warning("ultralytics not installed. YOLODetector will raise at runtime.")


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """
    Immutable result of a single object detection.

    Attributes:
        bbox:       [x1, y1, x2, y2] in pixel coordinates (top-left, bottom-right).
        confidence: Detection score in [0, 1].
        class_id:   COCO class integer ID.
        class_name: Human-readable class name.
    """
    bbox: List[float]          # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str = ""

    @property
    def center(self) -> Tuple[float, float]:
        """Return (cx, cy) centroid of the bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_tlwh(self) -> List[float]:
        """Convert to [top-left-x, top-left-y, width, height] (DeepSORT input)."""
        x1, y1, x2, y2 = self.bbox
        return [x1, y1, x2 - x1, y2 - y1]


# ── Detector class ────────────────────────────────────────────────────────────

class YOLODetector:
    """
    YOLOv8 object detector with class filtering and confidence thresholding.

    Args:
        model_path:           Path to .pt weights or model name (e.g., "yolov8n.pt").
        confidence_threshold: Minimum score to keep a detection.
        iou_threshold:        NMS IoU overlap threshold.
        image_size:           Frame resize before inference (must be multiple of 32).
        device:               "cpu", "cuda:0", or "mps".
        classes_of_interest:  List of COCO class IDs to keep. None = keep all.
        class_names:          Dict mapping class_id -> class_name.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.50,
        image_size: int = 640,
        device: str = "cpu",
        classes_of_interest: Optional[List[int]] = None,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        if _YOLO is None:
            raise ImportError(
                "ultralytics is required. Install it: pip install ultralytics"
            )

        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.device = device
        self.classes_of_interest = set(classes_of_interest) if classes_of_interest else None
        self.class_names: Dict[int, str] = class_names or {}

        logger.info("Loading YOLOv8 model: {} on device: {}", model_path, device)
        self._model = _YOLO(model_path)
        self._model.to(device)
        logger.success("YOLOv8 model loaded successfully.")

        self._inference_count = 0
        self._total_detections = 0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLOv8 inference on a single BGR frame.

        Args:
            frame: Input BGR numpy array (H, W, 3).

        Returns:
            List of Detection objects passing confidence + class filters.
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame passed to detector — skipping.")
            return []

        results = self._model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
            stream=False,
        )

        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                if self.classes_of_interest and class_id not in self.classes_of_interest:
                    continue
                detections.append(Detection(
                    bbox=box.xyxy[0].tolist(),
                    confidence=float(box.conf[0].item()),
                    class_id=class_id,
                    class_name=self.class_names.get(class_id, f"class_{class_id}"),
                ))

        self._inference_count += 1
        self._total_detections += len(detections)
        logger.debug("Frame #{} | detections={}", self._inference_count, len(detections))
        return detections

    def batch_detect(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """
        Run inference on a batch of frames (more efficient on GPU).

        Args:
            frames: List of BGR numpy arrays.

        Returns:
            List of detection lists, one per frame.
        """
        results_batch = self._model.predict(
            source=frames,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
            stream=False,
        )
        all_detections = []
        for result in results_batch:
            frame_dets = []
            for box in (result.boxes or []):
                class_id = int(box.cls[0].item())
                if self.classes_of_interest and class_id not in self.classes_of_interest:
                    continue
                frame_dets.append(Detection(
                    bbox=box.xyxy[0].tolist(),
                    confidence=float(box.conf[0].item()),
                    class_id=class_id,
                    class_name=self.class_names.get(class_id, f"class_{class_id}"),
                ))
            all_detections.append(frame_dets)
        return all_detections

    @property
    def stats(self) -> Dict[str, float]:
        """Return inference statistics."""
        return {
            "total_frames_processed": self._inference_count,
            "total_detections": self._total_detections,
            "avg_detections_per_frame": (
                self._total_detections / max(self._inference_count, 1)
            ),
        }

    @classmethod
    def from_config(cls, config: dict) -> "YOLODetector":
        """Factory: build YOLODetector from full pipeline config dict."""
        det_cfg = config.get("detection", {})
        return cls(
            model_path=det_cfg.get("model_path", "yolov8n.pt"),
            confidence_threshold=det_cfg.get("confidence_threshold", 0.40),
            iou_threshold=det_cfg.get("iou_threshold", 0.50),
            image_size=det_cfg.get("image_size", 640),
            device=det_cfg.get("device", "cpu"),
            classes_of_interest=det_cfg.get("classes_of_interest"),
            class_names={
                int(k): v for k, v in det_cfg.get("class_names", {}).items()
            },
        )
