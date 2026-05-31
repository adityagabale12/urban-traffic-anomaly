"""
src/features/feature_extractor.py
===================================
Traffic feature engineering pipeline.

Converts raw track trajectories into interpretable, ML-ready features:
  - Instantaneous & EMA-smoothed speed (km/h)
  - Movement direction (degrees, circular)
  - Acceleration (km/h per second)
  - Lateral deviation from own trajectory axis (lane change proxy)
  - Local object density (crowd detection proxy)
  - Trajectory curvature (Menger formula)

These features feed into the Isolation Forest anomaly detector.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

# ── Avoid circular import: Track is typed as Any at runtime ─────────────────
if TYPE_CHECKING:
    from src.tracking.deepsort_tracker import Track

_MPS_TO_KMH = 3.6       # m/s → km/h
_EMA_ALPHA  = 0.30      # Exponential moving average smoothing factor


# ── Per-track rolling state buffer ───────────────────────────────────────────

class TrackStateBuffer:
    """Rolling deque buffer of per-track measurements for one object."""

    def __init__(self, track_id: int, size: int = 60) -> None:
        self.track_id = track_id
        self.positions:      Deque[Tuple[float, float]] = deque(maxlen=size)
        self.timestamps:     Deque[int]                 = deque(maxlen=size)
        self.speeds_raw:     Deque[float]               = deque(maxlen=size)
        self.speeds_smooth:  Deque[float]               = deque(maxlen=size)
        self.directions:     Deque[float]               = deque(maxlen=size)
        self.accelerations:  Deque[float]               = deque(maxlen=size)
        # EMA state (persisted between frames)
        self.ema_speed: float = 0.0
        self.ema_dir:   float = 0.0


# ── Feature extractor ─────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Stateful, per-frame feature extractor for multi-object traffic tracks.

    Maintains one TrackStateBuffer per active track and incrementally updates
    features as new Track objects arrive from DeepSORTTracker.update().

    Args:
        fps:               Video frames-per-second (for speed in real units).
        pixels_per_meter:  Scene calibration: pixels per meter.
        speed_window:      Frames for speed direction smoothing.
        direction_window:  Frames for direction angle smoothing.
        min_track_length:  Minimum frames before features are marked valid.
    """

    def __init__(
        self,
        fps: float = 25.0,
        pixels_per_meter: float = 8.0,
        speed_window: int = 5,
        direction_window: int = 10,
        min_track_length: int = 8,
    ) -> None:
        self.fps               = max(fps, 1.0)
        self.pixels_per_meter  = max(pixels_per_meter, 0.1)
        self.speed_window      = speed_window
        self.direction_window  = direction_window
        self.min_track_length  = min_track_length
        self._mpp              = 1.0 / self.pixels_per_meter  # meters per pixel

        self._buffers: Dict[int, TrackStateBuffer] = {}
        self._records: List[dict] = []
        self._global_dirs: List[float] = []   # For dominant flow estimation

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(
        self,
        tracks: List,                          # List[Track]
        all_tracks_this_frame: Optional[List] = None,
    ) -> List[dict]:
        """
        Process confirmed tracks from one frame; return list of feature dicts.

        Args:
            tracks:                Tracks from DeepSORTTracker.update().
            all_tracks_this_frame: All tracks used for density calculation
                                   (defaults to same as tracks).

        Returns:
            List of feature dicts (one per track). Each dict is suitable as
            input to AnomalyDetector.update() and for CSV export.
        """
        all_centers = [t.center for t in (all_tracks_this_frame or tracks)]
        frame_features: List[dict] = []

        for track in tracks:
            tid = track.track_id
            buf = self._get_or_create_buffer(tid)

            cx, cy = track.center
            buf.positions.append((cx, cy))
            buf.timestamps.append(track.frame_idx)

            # ── Speed & acceleration ─────────────────────────────────────────
            speed_raw, accel = self._compute_speed_accel(buf)
            buf.speeds_raw.append(speed_raw)
            buf.ema_speed = _EMA_ALPHA * speed_raw + (1.0 - _EMA_ALPHA) * buf.ema_speed
            buf.speeds_smooth.append(buf.ema_speed)
            buf.accelerations.append(accel)

            # ── Direction ────────────────────────────────────────────────────
            direction_raw = self._compute_direction(buf)
            buf.ema_dir = self._circular_ema(buf.ema_dir, direction_raw, _EMA_ALPHA)
            buf.directions.append(buf.ema_dir)

            # ── Lateral deviation ─────────────────────────────────────────────
            lateral_dev = self._compute_lateral_deviation(buf)

            # ── Local density ─────────────────────────────────────────────────
            density = self._compute_local_density(cx, cy, all_centers, radius_px=150.0)

            # ── Curvature ────────────────────────────────────────────────────
            curvature = self._compute_curvature(buf)

            is_valid = len(buf.positions) >= self.min_track_length

            feat = {
                "track_id":              tid,
                "frame_idx":             track.frame_idx,
                "class_id":              track.class_id,
                "class_name":            track.class_name,
                "cx":                    round(cx, 2),
                "cy":                    round(cy, 2),
                "speed_kmh":             round(speed_raw, 3),
                "speed_smooth_kmh":      round(buf.ema_speed, 3),
                "acceleration_kmh_s":    round(accel, 3),
                "direction_deg":         round(direction_raw, 2),
                "direction_smooth_deg":  round(buf.ema_dir, 2),
                "lateral_deviation_px":  round(lateral_dev, 2),
                "local_density":         density,
                "curvature":             round(curvature, 6),
                "track_length":          len(buf.positions),
                "is_valid":              is_valid,
            }

            frame_features.append(feat)
            self._records.append(feat)

            # Feed valid directions into global histogram for flow detection
            if is_valid and speed_raw > 3.0:
                self._global_dirs.append(buf.ema_dir)

        return frame_features

    def get_dominant_flow_direction(self) -> float:
        """
        Circular mean of all observed directions where speed > threshold.
        Used to calibrate wrong-way detection.

        Returns:
            Dominant flow angle in degrees [0, 360).
        """
        if len(self._global_dirs) < 10:
            return 0.0
        rad = np.deg2rad(self._global_dirs)
        return float(math.degrees(math.atan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360)

    def to_dataframe(self) -> pd.DataFrame:
        """Return all accumulated feature records as a DataFrame."""
        if not self._records:
            return pd.DataFrame()
        return pd.DataFrame(self._records)

    def get_valid_feature_matrix(self) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Return (X, df) where X is the scaled numerical feature matrix for IF.
        Only rows with is_valid=True included.
        """
        df = self.to_dataframe()
        if df.empty:
            return np.empty((0, 0)), df

        valid_df = df[df["is_valid"]].copy()
        feature_cols = [
            "speed_smooth_kmh", "acceleration_kmh_s", "direction_smooth_deg",
            "lateral_deviation_px", "local_density", "curvature",
        ]
        cols = [c for c in feature_cols if c in valid_df.columns]
        X = valid_df[cols].fillna(0.0).values
        return X, valid_df.reset_index(drop=True)

    def save_csv(self, path: str) -> None:
        """Save all feature records to CSV."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        logger.info("Feature records saved -> {} ({} rows)", path, len(df))

    def reset(self) -> None:
        """Clear all state (use between videos)."""
        self._buffers.clear()
        self._records.clear()
        self._global_dirs.clear()

    # ── Private helpers ────────────────────────────────────────────────────────

    def _get_or_create_buffer(self, track_id: int) -> TrackStateBuffer:
        if track_id not in self._buffers:
            self._buffers[track_id] = TrackStateBuffer(track_id)
        return self._buffers[track_id]

    def _compute_speed_accel(self, buf: TrackStateBuffer) -> Tuple[float, float]:
        """
        speed  = euclidean_displacement(px) * fps * mpp * 3.6  [km/h]
        accel  = Δspeed / (1/fps)                               [km/h/s]
        """
        if len(buf.positions) < 2:
            return 0.0, 0.0

        (x0, y0), (x1, y1) = buf.positions[-2], buf.positions[-1]
        disp_px  = math.hypot(x1 - x0, y1 - y0)
        speed_ms = disp_px * self._mpp * self.fps
        speed_kh = speed_ms * _MPS_TO_KMH

        accel = 0.0
        if len(buf.speeds_raw) >= 1:
            accel = (speed_kh - buf.speeds_raw[-1]) * self.fps   # Δv * fps = Δv/(1/fps)

        return speed_kh, accel

    def _compute_direction(self, buf: TrackStateBuffer) -> float:
        """
        Movement direction in degrees [0, 360).
        Convention: 0° = East, 90° = South (image y-axis is down).
        Uses last `direction_window` points for noise reduction.
        """
        if len(buf.positions) < 2:
            return buf.ema_dir

        n   = min(len(buf.positions), self.direction_window)
        pts = list(buf.positions)[-n:]
        dx  = pts[-1][0] - pts[0][0]
        dy  = pts[-1][1] - pts[0][1]

        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return buf.ema_dir   # Stationary; keep last direction

        return math.degrees(math.atan2(dy, dx)) % 360.0

    def _compute_lateral_deviation(self, buf: TrackStateBuffer) -> float:
        """
        Perpendicular distance (px) of the current position from
        the least-squares line fitted to recent trajectory points.
        High deviation -> likely lane change or erratic driving.
        """
        if len(buf.positions) < 5:
            return 0.0

        pts = np.array(list(buf.positions)[-20:])
        xs, ys = pts[:, 0], pts[:, 1]

        # Degenerate: all x-values identical (vertical motion)
        if np.std(xs) < 1e-6:
            return 0.0

        a, b = np.polyfit(xs, ys, 1)           # y = a*x + b
        x_c, y_c = pts[-1]
        # Point-to-line distance: |a*x - y + b| / sqrt(a²+1)
        return float(abs(a * x_c - y_c + b) / math.sqrt(a * a + 1.0))

    @staticmethod
    def _compute_local_density(
        cx: float,
        cy: float,
        all_centers: List[Tuple[float, float]],
        radius_px: float = 150.0,
    ) -> int:
        """Count other objects within `radius_px` of (cx, cy)."""
        r2 = radius_px * radius_px
        return sum(
            1 for (ox, oy) in all_centers
            if 0 < (ox - cx) ** 2 + (oy - cy) ** 2 <= r2
        )

    @staticmethod
    def _compute_curvature(buf: TrackStateBuffer) -> float:
        """
        Menger curvature of the last 3 positions.
        curvature = 4*Area(p1,p2,p3) / (|p1p2| * |p2p3| * |p1p3|)
        Returns 0.0 for collinear (straight) points.
        """
        if len(buf.positions) < 3:
            return 0.0

        p1 = np.array(buf.positions[-3])
        p2 = np.array(buf.positions[-2])
        p3 = np.array(buf.positions[-1])

        a = float(np.linalg.norm(p2 - p1))
        b = float(np.linalg.norm(p3 - p2))
        c = float(np.linalg.norm(p3 - p1))
        denom = a * b * c
        if denom < 1e-9:
            return 0.0

        # np.cross on 2D vectors: use scalar form (p1p2 x p1p3)
        v1 = p2 - p1
        v2 = p3 - p1
        area = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / 2.0
        return (4.0 * area) / denom

    @staticmethod
    def _circular_ema(old: float, new: float, alpha: float) -> float:
        """EMA for circular (angular) quantities; handles 0°/360° wrap."""
        diff = ((new - old + 180.0) % 360.0) - 180.0
        return (old + alpha * diff) % 360.0

    @classmethod
    def from_config(cls, config: dict) -> "FeatureExtractor":
        """Factory: build from full pipeline config dict."""
        f = config.get("features", {})
        return cls(
            fps=float(f.get("fps", 25.0)),
            pixels_per_meter=float(f.get("pixels_per_meter", 8.0)),
            speed_window=int(f.get("speed_window", 5)),
            direction_window=int(f.get("direction_window", 10)),
            min_track_length=int(f.get("min_track_length", 8)),
        )
