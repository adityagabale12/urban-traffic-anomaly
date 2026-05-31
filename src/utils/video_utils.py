"""
src/utils/video_utils.py
========================
OpenCV-based video I/O helpers used across the pipeline.
Handles frame reading, writing, and metadata extraction.
"""

from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


class VideoReader:
    """
    Context-managed OpenCV video reader with metadata caching.

    Usage:
        with VideoReader("clip.mp4") as vr:
            for frame_idx, frame in vr.frames():
                process(frame)
    """

    def __init__(self, source: str | int) -> None:
        """
        Args:
            source: Path to video file OR integer index for webcam.
        """
        self.source = source
        self._cap: Optional[cv2.VideoCapture] = None

    # ── Context manager ──────────────────────────────────────────────────────
    def __enter__(self) -> "VideoReader":
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise IOError(f"Cannot open video source: {self.source}")
        logger.info(
            "Opened video | source={} | fps={:.1f} | frames={} | WxH={}x{}",
            self.source,
            self.fps,
            self.total_frames,
            self.width,
            self.height,
        )
        return self

    def __exit__(self, *_) -> None:
        if self._cap:
            self._cap.release()
            logger.debug("VideoReader released: {}", self.source)

    # ── Properties ───────────────────────────────────────────────────────────
    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) if self._cap else 0.0

    @property
    def total_frames(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self._cap else 0

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self._cap else 0

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self._cap else 0

    @property
    def metadata(self) -> dict:
        return {
            "source": str(self.source),
            "fps": self.fps,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height,
            "duration_sec": self.total_frames / max(self.fps, 1),
        }

    # ── Frame generator ──────────────────────────────────────────────────────
    def frames(
        self, skip_frames: int = 0
    ) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Yield (frame_index, BGR frame) pairs.

        Args:
            skip_frames: Process every Nth frame (0 = every frame).
                         Useful to reduce compute load on high-FPS video.

        Yields:
            Tuple of (frame_index: int, frame: np.ndarray)
        """
        frame_idx = 0
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            # Skip frames to reduce processing load
            if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                frame_idx += 1
                continue

            yield frame_idx, frame
            frame_idx += 1

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame. Returns (success, frame)."""
        return self._cap.read()


class VideoWriter:
    """
    Context-managed OpenCV video writer for annotated output.

    Usage:
        with VideoWriter("out.mp4", fps=25, width=1280, height=720) as vw:
            vw.write(annotated_frame)
    """

    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        codec: str = "mp4v",
    ) -> None:
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self.codec = codec
        self._writer: Optional[cv2.VideoWriter] = None
        self._frame_count = 0

    def __enter__(self) -> "VideoWriter":
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self._writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, (self.width, self.height)
        )
        if not self._writer.isOpened():
            raise IOError(f"Cannot open VideoWriter at: {self.output_path}")
        logger.info("VideoWriter opened: {}", self.output_path)
        return self

    def __exit__(self, *_) -> None:
        if self._writer:
            self._writer.release()
            logger.info(
                "VideoWriter closed | path={} | frames_written={}",
                self.output_path,
                self._frame_count,
            )

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame."""
        self._writer.write(frame)
        self._frame_count += 1


# ── Standalone helper functions ──────────────────────────────────────────────

def resize_frame(
    frame: np.ndarray,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> np.ndarray:
    """
    Resize frame while preserving aspect ratio if only one dimension given.

    Args:
        frame: Input BGR frame.
        target_width: Target width in pixels.
        target_height: Target height in pixels.

    Returns:
        Resized frame.
    """
    h, w = frame.shape[:2]
    if target_width and target_height:
        return cv2.resize(frame, (target_width, target_height))
    if target_width:
        scale = target_width / w
        return cv2.resize(frame, (target_width, int(h * scale)))
    if target_height:
        scale = target_height / h
        return cv2.resize(frame, (int(w * scale), target_height))
    return frame


def draw_text_with_background(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.55,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
    padding: int = 4,
) -> np.ndarray:
    """
    Draw text with a solid background rectangle for readability over video.

    Args:
        frame:      BGR frame to draw on (modified in-place).
        text:       String to render.
        position:   (x, y) top-left anchor of the text.
        font_scale: OpenCV font scale.
        text_color: BGR text color.
        bg_color:   BGR background rectangle color.
        thickness:  Text stroke thickness.
        padding:    Pixel padding around text inside background.

    Returns:
        Annotated frame (same object, modified in-place).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position

    # Draw filled background rectangle
    cv2.rectangle(
        frame,
        (x - padding, y - th - padding),
        (x + tw + padding, y + baseline + padding),
        bg_color,
        cv2.FILLED,
    )
    # Draw text on top
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
    return frame
