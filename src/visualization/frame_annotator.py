"""
src/visualization/frame_annotator.py
======================================
Renders all detection, tracking, and anomaly overlays onto video frames.

Responsible for:
  - Bounding boxes with class + ID labels
  - Speed text overlay per track
  - Fading trajectory trail lines
  - Anomaly highlight boxes (semi-transparent fill)
  - Anomaly alert banners (top-right corner)
  - Minimal HUD (frame index, track count, anomaly count)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Avoid circular import: use strings for type hints from other src modules
# These types are only referenced in function signatures, not at class body level.

# ── Class colour palette (BGR) ────────────────────────────────────────────────
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car":         (86,  180, 233),
    "motorcycle":  (230, 159,   0),
    "bus":         (  0, 158, 115),
    "truck":       (213,  94,   0),
    "person":      (204, 121, 167),
    "unknown":     (180, 180, 180),
}

_FONT        = cv2.FONT_HERSHEY_SIMPLEX
_MAX_BANNERS = 4          # Max simultaneous anomaly banners on screen


def _draw_text_bg(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    scale: float = 0.50,
    fg: Tuple[int, int, int] = (255, 255, 255),
    bg: Tuple[int, int, int] = (0,   0,   0),
    thickness: int = 1,
    pad: int = 4,
) -> None:
    """Draw text with a filled-rectangle background for readability."""
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    x, y = pos
    cv2.rectangle(frame, (x - pad, y - th - pad), (x + tw + pad, y + baseline + pad), bg, cv2.FILLED)
    cv2.putText(frame, text, (x, y), _FONT, scale, fg, thickness, cv2.LINE_AA)


class FrameAnnotator:
    """
    Stateful frame annotator. Maintains trail history and active banners.

    Args:
        draw_tracks:     Render bounding boxes + ID labels.
        draw_trails:     Render trajectory trail polylines.
        draw_speed:      Overlay speed text under each track.
        draw_anomalies:  Highlight anomalous tracks and show banners.
        trail_length:    Number of past positions to draw as trail.
        font_scale:      Base OpenCV font scale.
        banner_duration: Frames to keep an anomaly banner visible.
    """

    def __init__(
        self,
        draw_tracks: bool = True,
        draw_trails: bool = True,
        draw_speed: bool = True,
        draw_anomalies: bool = True,
        trail_length: int = 30,
        font_scale: float = 0.52,
        banner_duration: int = 45,
    ) -> None:
        self.draw_tracks    = draw_tracks
        self.draw_trails    = draw_trails
        self.draw_speed     = draw_speed
        self.draw_anomalies = draw_anomalies
        self.trail_length   = trail_length
        self.font_scale     = font_scale
        self.banner_duration = banner_duration

        # track_id -> list of (cx, cy) for trail rendering
        self._trail_history: Dict[int, List[Tuple[int, int]]] = {}
        # Active anomaly banners: [(event_dict, expire_frame), ...]
        self._active_banners: List[Tuple[dict, int]] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def annotate(
        self,
        frame: np.ndarray,
        tracks: List,                    # List[Track]
        anomaly_events: List,            # List[AnomalyEvent]
        track_histories: Optional[Dict[int, List[Tuple[float, float]]]] = None,
        feature_map: Optional[Dict[int, dict]] = None,
        frame_idx: int = 0,
    ) -> np.ndarray:
        """
        Compose all annotations onto a copy of the frame.

        Args:
            frame:           Input BGR frame (not modified).
            tracks:          Confirmed Track objects from this frame.
            anomaly_events:  AnomalyEvent objects detected this frame.
            track_histories: Dict of track_id -> list of (cx,cy) positions.
            feature_map:     Dict of track_id -> feature dict (for speed).
            frame_idx:       Current video frame index.

        Returns:
            New annotated BGR frame.
        """
        out = frame.copy()
        fm  = feature_map or {}

        # Build quick lookup: track_id -> anomaly_event
        anomaly_by_track: Dict[int, object] = {e.track_id: e for e in anomaly_events}

        # 1. Trails
        if self.draw_trails and track_histories:
            for track in tracks:
                hist = track_histories.get(track.track_id, [])
                self._render_trail(out, track.track_id, hist, track.class_name)

        # 2. Bounding boxes + labels
        if self.draw_tracks:
            for track in tracks:
                self._render_track(
                    out, track,
                    feat=fm.get(track.track_id, {}),
                    anomaly=anomaly_by_track.get(track.track_id),
                )

        # 3. Anomaly highlight + banners
        if self.draw_anomalies:
            for ev in anomaly_events:
                self._render_anomaly_highlight(out, ev)
            self._update_banners(anomaly_events, frame_idx)
            self._render_banners(out, frame_idx)

        # 4. HUD
        self._render_hud(out, len(tracks), len(anomaly_events), frame_idx)
        return out

    # ── Rendering helpers ──────────────────────────────────────────────────────

    def _render_track(self, frame: np.ndarray, track, feat: dict, anomaly) -> None:
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        base_color = CLASS_COLORS.get(track.class_name, CLASS_COLORS["unknown"])
        color      = anomaly.color_bgr if anomaly else base_color
        thickness  = 3 if anomaly else 2

        # Glow border for anomalous tracks
        if anomaly:
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 5)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label: class + ID
        _draw_text_bg(
            frame, f"{track.class_name} #{track.track_id}",
            (x1, y1 - 6), scale=self.font_scale, bg=color,
        )

        # Speed label
        if self.draw_speed and feat:
            spd = feat.get("speed_smooth_kmh", 0.0)
            _draw_text_bg(
                frame, f"{spd:.1f} km/h",
                (x1, y2 + 14), scale=self.font_scale - 0.06, bg=(30, 30, 30),
            )

    def _render_trail(
        self,
        frame: np.ndarray,
        track_id: int,
        history: List[Tuple[float, float]],
        class_name: str,
    ) -> None:
        if len(history) < 2:
            return
        color = CLASS_COLORS.get(class_name, CLASS_COLORS["unknown"])
        pts   = [(int(x), int(y)) for x, y in history[-self.trail_length:]]
        n     = len(pts)
        for i in range(1, n):
            alpha     = i / n
            thickness = max(1, int(3 * alpha))
            fade      = tuple(int(c * alpha) for c in color)
            cv2.line(frame, pts[i - 1], pts[i], fade, thickness)

    def _render_anomaly_highlight(self, frame: np.ndarray, ev) -> None:
        cx, cy = int(ev.cx), int(ev.cy)
        r = 50
        overlay = frame.copy()
        cv2.rectangle(overlay, (cx - r, cy - r), (cx + r, cy + r), ev.color_bgr, cv2.FILLED)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
        cv2.putText(frame, "!", (cx - 5, cy + 8), _FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    def _update_banners(self, events: List, frame_idx: int) -> None:
        # Expire old
        self._active_banners = [
            (e, exp) for e, exp in self._active_banners if exp > frame_idx
        ]
        # Add new (avoid duplicate anomaly types)
        existing_types = {e["anomaly_type"] for e, _ in self._active_banners}
        for ev in events:
            if ev.anomaly_type.value not in existing_types:
                self._active_banners.append((ev.to_dict(), frame_idx + self.banner_duration))
                existing_types.add(ev.anomaly_type.value)
        self._active_banners = self._active_banners[-_MAX_BANNERS:]

    def _render_banners(self, frame: np.ndarray, frame_idx: int) -> None:
        h, w   = frame.shape[:2]
        bw, bh = 340, 34
        x0     = w - bw - 10

        # Import here to resolve color lookup
        from src.anomaly.anomaly_detector import AnomalyType
        _BANNER_COLORS = {
            "wrong_way_driving":   (0,   0, 220),
            "sudden_stopping":     (0, 140, 255),
            "abnormal_speed":      (0, 220, 220),
            "crowd_gathering":     (200,  0, 200),
            "lane_deviation":      (200, 100,  0),
            "statistical_anomaly": (120,  60, 160),
        }

        for i, (ev_dict, expire) in enumerate(self._active_banners):
            y     = 10 + i * (bh + 4)
            alpha = min(1.0, (expire - frame_idx) / 10.0)
            color = _BANNER_COLORS.get(ev_dict.get("anomaly_type", ""), (80, 80, 80))

            overlay = frame.copy()
            cv2.rectangle(overlay, (x0, y), (x0 + bw, y + bh), color, cv2.FILLED)
            cv2.addWeighted(overlay, alpha * 0.82, frame, 1 - alpha * 0.82, 0, frame)

            atype = ev_dict.get("anomaly_type", "").replace("_", " ").upper()
            label = f"! {atype} | Track #{ev_dict.get('track_id','?')}"
            cv2.putText(frame, label, (x0 + 8, y + 22), _FONT, 0.46,
                        (255, 255, 255), 1, cv2.LINE_AA)

    def _render_hud(
        self, frame: np.ndarray,
        n_tracks: int, n_anomalies: int, frame_idx: int,
    ) -> None:
        h = frame.shape[0]
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, h - 70), (210, h - 5), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, line in enumerate([
            f"Frame : {frame_idx:05d}",
            f"Tracks: {n_tracks}",
            f"Alerts: {n_anomalies}",
        ]):
            cv2.putText(frame, line, (10, h - 50 + i * 18),
                        _FONT, 0.44, (180, 255, 180), 1, cv2.LINE_AA)
