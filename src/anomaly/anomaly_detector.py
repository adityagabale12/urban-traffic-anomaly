"""
src/anomaly/anomaly_detector.py
================================
Dual-layer anomaly detection engine:

  Layer 1 — Rule-Based:  Fast, interpretable, domain-driven heuristics.
             Catches known anomaly patterns with zero training data.

  Layer 2 — ML-Based:    Isolation Forest trained on feature vectors.
             Catches unknown/emerging anomaly patterns statistically.

Both layers produce labeled anomaly events that are merged and deduplicated.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


# ── Anomaly type taxonomy ─────────────────────────────────────────────────────

class AnomalyType(str, Enum):
    """All supported anomaly categories."""
    WRONG_WAY        = "wrong_way_driving"
    SUDDEN_STOP      = "sudden_stopping"
    ABNORMAL_SPEED   = "abnormal_speed"
    CROWD_GATHERING  = "crowd_gathering"
    LANE_DEVIATION   = "lane_deviation"
    STATISTICAL      = "statistical_anomaly"   # Isolation Forest catch-all


# ── Anomaly event ─────────────────────────────────────────────────────────────

@dataclass
class AnomalyEvent:
    """
    A detected anomaly instance associated with a specific track and frame.

    Attributes:
        track_id:     Object track that triggered this anomaly.
        frame_idx:    Video frame index.
        anomaly_type: Category of anomaly.
        severity:     0.0–1.0 severity score (higher = worse).
        description:  Human-readable explanation.
        cx, cy:       Location of the object on the frame.
        class_name:   Object type (car, person, etc.).
        details:      Extra key-value metadata.
    """
    track_id: int
    frame_idx: int
    anomaly_type: AnomalyType
    severity: float                        # [0, 1]
    description: str
    cx: float = 0.0
    cy: float = 0.0
    class_name: str = "unknown"
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "frame_idx": self.frame_idx,
            "anomaly_type": self.anomaly_type.value,
            "severity": round(self.severity, 4),
            "description": self.description,
            "cx": self.cx,
            "cy": self.cy,
            "class_name": self.class_name,
            **self.details,
        }

    @property
    def color_bgr(self) -> Tuple[int, int, int]:
        """BGR color for on-screen rendering, varying by anomaly type."""
        palette = {
            AnomalyType.WRONG_WAY:       (0, 0, 255),     # Red
            AnomalyType.SUDDEN_STOP:     (0, 165, 255),   # Orange
            AnomalyType.ABNORMAL_SPEED:  (0, 255, 255),   # Yellow
            AnomalyType.CROWD_GATHERING: (255, 0, 255),   # Magenta
            AnomalyType.LANE_DEVIATION:  (255, 128, 0),   # Blue-ish
            AnomalyType.STATISTICAL:     (128, 0, 128),   # Purple
        }
        return palette.get(self.anomaly_type, (255, 255, 255))


# ── Anomaly detector ──────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Two-layer anomaly detection: rule-based + Isolation Forest.

    Workflow:
      1. Call update(features) on each frame's feature list.
         → Runs rule-based checks immediately (no training needed).
      2. After processing all frames, call fit_isolation_forest(df).
         → Trains IF on the full feature matrix.
      3. Call predict_isolation_forest(df) to get ML anomaly labels.
      4. Use merge_all_events() for the complete anomaly list.

    Args:
        thresholds:     Dict of rule-based threshold values (from config).
        if_params:      Dict of Isolation Forest hyperparameters.
        dominant_flow:  Dominant traffic direction in degrees (for wrong-way).
    """

    # Feature columns used by Isolation Forest (must match feature_extractor)
    _FEATURE_COLS = [
        "speed_smooth_kmh",
        "acceleration_kmh_s",
        "direction_smooth_deg",
        "lateral_deviation_px",
        "local_density",
        "curvature",
    ]

    def __init__(
        self,
        thresholds: Optional[dict] = None,
        if_params: Optional[dict] = None,
        dominant_flow: float = 0.0,
    ) -> None:
        self.thresholds = thresholds or self._default_thresholds()
        self.dominant_flow = dominant_flow

        # ── Isolation Forest ──────────────────────────────────────────────────
        if_p = if_params or {}
        self._scaler = RobustScaler()    # Robust to outliers in traffic data
        self._iforest = IsolationForest(
            n_estimators=if_p.get("n_estimators", 200),
            contamination=if_p.get("contamination", 0.05),
            max_samples=if_p.get("max_samples", "auto"),
            random_state=if_p.get("random_state", 42),
            max_features=if_p.get("max_features", 1.0),
            n_jobs=-1,    # Use all CPU cores
        )
        self._is_trained = False

        # ── Event storage ─────────────────────────────────────────────────────
        self._rule_events: List[AnomalyEvent] = []
        self._ml_events: List[AnomalyEvent] = []

        # Deduplicate: track_id + type flagged recently → cool-down frames
        self._cooldown: Dict[Tuple[int, AnomalyType], int] = {}
        self._cooldown_frames = 15   # Don't re-fire same anomaly within N frames

        logger.info(
            "AnomalyDetector initialized | dominant_flow={:.1f}°", dominant_flow
        )

    # ── Real-time rule-based detection ────────────────────────────────────────

    def update(self, features: List[dict]) -> List[AnomalyEvent]:
        """
        Run rule-based checks on current frame's feature list.
        Called once per frame during inference.

        Args:
            features: List of feature dicts from FeatureExtractor.update().

        Returns:
            List of new AnomalyEvents detected in this frame.
        """
        frame_events: List[AnomalyEvent] = []
        current_frame = features[0]["frame_idx"] if features else 0

        for feat in features:
            if not feat.get("is_valid", False):
                continue  # Skip tracks without enough history

            tid = feat["track_id"]
            frame = feat["frame_idx"]

            # ── Check each rule ────────────────────────────────────────────────
            events = [
                self._check_wrong_way(feat),
                self._check_sudden_stop(feat),
                self._check_abnormal_speed(feat),
                self._check_crowd_gathering(feat),
                self._check_lane_deviation(feat),
            ]

            for event in events:
                if event is None:
                    continue
                # Apply cool-down to prevent alert spam
                key = (event.track_id, event.anomaly_type)
                if self._cooldown.get(key, 0) < current_frame:
                    frame_events.append(event)
                    self._rule_events.append(event)
                    self._cooldown[key] = current_frame + self._cooldown_frames

        return frame_events

    # ── Isolation Forest ML training & inference ──────────────────────────────

    def fit_isolation_forest(self, feature_df: pd.DataFrame) -> None:
        """
        Train Isolation Forest on the full feature matrix collected during video processing.
        Should be called AFTER all frames have been processed.

        Args:
            feature_df: DataFrame output of FeatureExtractor.to_dataframe().
        """
        valid_df = feature_df[feature_df.get("is_valid", True)].copy()
        cols = [c for c in self._FEATURE_COLS if c in valid_df.columns]

        if len(valid_df) < 20:
            logger.warning("Too few samples ({}) to train Isolation Forest.", len(valid_df))
            return

        X = valid_df[cols].fillna(0.0).values
        X_scaled = self._scaler.fit_transform(X)

        self._iforest.fit(X_scaled)
        self._is_trained = True
        logger.success(
            "Isolation Forest trained on {} samples | {} features", len(X), len(cols)
        )

    def predict_isolation_forest(
        self, feature_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[AnomalyEvent]]:
        """
        Run Isolation Forest inference on the feature DataFrame.
        Returns augmented DataFrame + list of AnomalyEvent objects.

        Args:
            feature_df: Full feature DataFrame.

        Returns:
            (annotated_df, ml_events_list)
        """
        if not self._is_trained:
            logger.warning("Isolation Forest not trained; run fit_isolation_forest() first.")
            feature_df["if_anomaly"] = False
            feature_df["if_score"] = 0.0
            return feature_df, []

        valid_mask = feature_df.get("is_valid", pd.Series(True, index=feature_df.index))
        cols = [c for c in self._FEATURE_COLS if c in feature_df.columns]
        X = feature_df.loc[valid_mask, cols].fillna(0.0).values
        X_scaled = self._scaler.transform(X)

        # Isolation Forest: -1 = anomaly, 1 = normal
        preds = self._iforest.predict(X_scaled)                  # [-1, 1]
        scores = self._iforest.score_samples(X_scaled)           # negative = anomalous

        feature_df["if_anomaly"] = False
        feature_df["if_score"] = 0.0
        feature_df.loc[valid_mask, "if_anomaly"] = (preds == -1)
        feature_df.loc[valid_mask, "if_score"] = scores

        # ── Build AnomalyEvent objects for IF detections ──────────────────────
        ml_events: List[AnomalyEvent] = []
        anom_rows = feature_df[feature_df["if_anomaly"]]

        for _, row in anom_rows.iterrows():
            # Normalize score to [0,1] severity (more negative = higher severity)
            raw_score = float(row["if_score"])
            severity = min(1.0, max(0.0, -raw_score / 0.5))

            event = AnomalyEvent(
                track_id=int(row["track_id"]),
                frame_idx=int(row["frame_idx"]),
                anomaly_type=AnomalyType.STATISTICAL,
                severity=severity,
                description=f"Statistical anomaly (IF score={raw_score:.3f})",
                cx=float(row.get("cx", 0)),
                cy=float(row.get("cy", 0)),
                class_name=str(row.get("class_name", "unknown")),
                details={"if_score": raw_score},
            )
            ml_events.append(event)

        self._ml_events.extend(ml_events)
        logger.info(
            "Isolation Forest flagged {}/{} rows as anomalous.",
            len(anom_rows), len(feature_df)
        )
        return feature_df, ml_events

    # ── Result accessors ──────────────────────────────────────────────────────

    def all_events(self) -> List[AnomalyEvent]:
        """Return all detected anomaly events (rule-based + ML)."""
        return self._rule_events + self._ml_events

    def to_dataframe(self) -> pd.DataFrame:
        """Return all events as a DataFrame for export/visualization."""
        if not self.all_events():
            return pd.DataFrame()
        return pd.DataFrame([e.to_dict() for e in self.all_events()])

    def save_csv(self, path: str) -> None:
        """Save all anomaly events to CSV."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        logger.info("Anomaly events saved → {} ({} rows)", path, len(df))

    def save_model(self, path: str) -> None:
        """Persist trained scaler + Isolation Forest to disk."""
        model_data = {"scaler": self._scaler, "iforest": self._iforest}
        with open(path, "wb") as f:
            pickle.dump(model_data, f)
        logger.info("Anomaly model saved → {}", path)

    def load_model(self, path: str) -> None:
        """Load pre-trained scaler + Isolation Forest from disk."""
        with open(path, "rb") as f:
            model_data = pickle.load(f)
        self._scaler = model_data["scaler"]
        self._iforest = model_data["iforest"]
        self._is_trained = True
        logger.info("Anomaly model loaded from: {}", path)

    # ── Rule-based checks ─────────────────────────────────────────────────────

    def _check_wrong_way(self, feat: dict) -> Optional[AnomalyEvent]:
        """
        Flag if an object moves in roughly the opposite direction of traffic flow.
        Condition: angular difference from dominant_flow > threshold AND speed > min.
        """
        th = self.thresholds.get("wrong_way", {})
        angle_thresh = th.get("angle_deviation_deg", 150)
        min_speed = th.get("min_speed_kmh", 5)

        speed = feat.get("speed_smooth_kmh", 0)
        direction = feat.get("direction_smooth_deg", 0)

        if speed < min_speed:
            return None  # Too slow to determine direction reliably

        # Compute angular difference (circular)
        diff = abs((direction - self.dominant_flow + 180) % 360 - 180)
        if diff > angle_thresh:
            severity = min(1.0, (diff - angle_thresh) / (180 - angle_thresh))
            return AnomalyEvent(
                track_id=feat["track_id"],
                frame_idx=feat["frame_idx"],
                anomaly_type=AnomalyType.WRONG_WAY,
                severity=severity,
                description=(
                    f"Wrong-way driving | dir={direction:.0f}° | "
                    f"flow={self.dominant_flow:.0f}° | diff={diff:.0f}°"
                ),
                cx=feat["cx"], cy=feat["cy"],
                class_name=feat.get("class_name", ""),
                details={"angle_diff_deg": round(diff, 1), "speed_kmh": round(speed, 1)},
            )
        return None

    def _check_sudden_stop(self, feat: dict) -> Optional[AnomalyEvent]:
        """
        Flag if an object decelerates extremely quickly (large negative acceleration).
        """
        th = self.thresholds.get("sudden_stop", {})
        speed_drop = th.get("speed_drop_kmh", 20)

        accel = feat.get("acceleration_kmh_s", 0)
        # Sudden stop = high deceleration (negative acceleration)
        if accel < -speed_drop:
            severity = min(1.0, abs(accel) / 100.0)
            return AnomalyEvent(
                track_id=feat["track_id"],
                frame_idx=feat["frame_idx"],
                anomaly_type=AnomalyType.SUDDEN_STOP,
                severity=severity,
                description=f"Sudden stop | deceleration={accel:.1f} km/h/s",
                cx=feat["cx"], cy=feat["cy"],
                class_name=feat.get("class_name", ""),
                details={"acceleration": round(accel, 2)},
            )
        return None

    def _check_abnormal_speed(self, feat: dict) -> Optional[AnomalyEvent]:
        """
        Flag objects moving significantly above or below normal traffic speed.
        """
        th = self.thresholds.get("abnormal_speed", {})
        max_kmh = th.get("max_speed_kmh", 120)
        min_kmh = th.get("min_speed_kmh", 2)

        speed = feat.get("speed_smooth_kmh", 0)
        class_name = feat.get("class_name", "")

        # Persons walking fast is OK; only flag vehicles at high speed
        if class_name == "person" and speed > 25:
            return None   # Running person; skip

        if speed > max_kmh:
            severity = min(1.0, (speed - max_kmh) / 60.0)
            return AnomalyEvent(
                track_id=feat["track_id"],
                frame_idx=feat["frame_idx"],
                anomaly_type=AnomalyType.ABNORMAL_SPEED,
                severity=severity,
                description=f"Speeding | {speed:.1f} km/h (max {max_kmh})",
                cx=feat["cx"], cy=feat["cy"],
                class_name=class_name,
                details={"speed_kmh": round(speed, 1)},
            )

        # Very slow moving vehicle (possible stall, obstruction)
        if 0 < speed < min_kmh and class_name in ("car", "bus", "truck"):
            return AnomalyEvent(
                track_id=feat["track_id"],
                frame_idx=feat["frame_idx"],
                anomaly_type=AnomalyType.ABNORMAL_SPEED,
                severity=0.4,
                description=f"Very slow vehicle | {speed:.1f} km/h",
                cx=feat["cx"], cy=feat["cy"],
                class_name=class_name,
                details={"speed_kmh": round(speed, 1)},
            )
        return None

    def _check_crowd_gathering(self, feat: dict) -> Optional[AnomalyEvent]:
        """
        Flag unusual concentration of people in a small area.
        """
        th = self.thresholds.get("crowd_gathering", {})
        density_thresh = th.get("density_threshold", 8)

        density = feat.get("local_density", 0)
        class_name = feat.get("class_name", "")

        if class_name == "person" and density >= density_thresh:
            severity = min(1.0, density / (density_thresh * 2))
            return AnomalyEvent(
                track_id=feat["track_id"],
                frame_idx=feat["frame_idx"],
                anomaly_type=AnomalyType.CROWD_GATHERING,
                severity=severity,
                description=f"Crowd gathering | {density} persons nearby",
                cx=feat["cx"], cy=feat["cy"],
                class_name=class_name,
                details={"local_density": density},
            )
        return None

    def _check_lane_deviation(self, feat: dict) -> Optional[AnomalyEvent]:
        """
        Flag significant lateral drift from a vehicle's own trajectory axis.
        """
        th = self.thresholds.get("lane_deviation", {})
        lat_thresh = th.get("lateral_shift_px", 60)

        lateral = feat.get("lateral_deviation_px", 0)
        class_name = feat.get("class_name", "")

        if class_name in ("car", "bus", "truck", "motorcycle") and lateral > lat_thresh:
            severity = min(1.0, lateral / (lat_thresh * 2))
            return AnomalyEvent(
                track_id=feat["track_id"],
                frame_idx=feat["frame_idx"],
                anomaly_type=AnomalyType.LANE_DEVIATION,
                severity=severity,
                description=f"Lane deviation | lateral shift={lateral:.1f}px",
                cx=feat["cx"], cy=feat["cy"],
                class_name=class_name,
                details={"lateral_deviation_px": round(lateral, 1)},
            )
        return None

    # ── Default thresholds ─────────────────────────────────────────────────────

    @staticmethod
    def _default_thresholds() -> dict:
        return {
            "wrong_way":      {"angle_deviation_deg": 150, "min_speed_kmh": 5},
            "sudden_stop":    {"speed_drop_kmh": 20, "window_frames": 5},
            "abnormal_speed": {"max_speed_kmh": 120, "min_speed_kmh": 2},
            "crowd_gathering":{"density_threshold": 8, "box_size_px": 150},
            "lane_deviation": {"lateral_shift_px": 60},
        }

    @classmethod
    def from_config(cls, config: dict, dominant_flow: float = 0.0) -> "AnomalyDetector":
        """Factory: build AnomalyDetector from full pipeline config."""
        a = config.get("anomaly", {})
        return cls(
            thresholds=a.get("thresholds", {}),
            if_params=a.get("isolation_forest", {}),
            dominant_flow=dominant_flow,
        )
