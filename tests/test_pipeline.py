"""
tests/test_pipeline.py
=======================
Unit tests for all major pipeline components.
Run with: pytest tests/ -v
"""

import math
import unittest
from collections import deque
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Test: Detection data structures
# ─────────────────────────────────────────────────────────────────────────────

class TestDetection(unittest.TestCase):
    def setUp(self):
        from src.detection.yolo_detector import Detection
        self.det = Detection(
            bbox=[100.0, 200.0, 300.0, 400.0],
            confidence=0.87,
            class_id=2,
            class_name="car",
        )

    def test_center(self):
        cx, cy = self.det.center
        self.assertAlmostEqual(cx, 200.0)
        self.assertAlmostEqual(cy, 300.0)

    def test_width_height(self):
        self.assertAlmostEqual(self.det.width, 200.0)
        self.assertAlmostEqual(self.det.height, 200.0)

    def test_area(self):
        self.assertAlmostEqual(self.det.area, 40000.0)

    def test_to_tlwh(self):
        tlwh = self.det.to_tlwh()
        self.assertEqual(tlwh, [100.0, 200.0, 200.0, 200.0])


# ─────────────────────────────────────────────────────────────────────────────
# Test: Track data structures
# ─────────────────────────────────────────────────────────────────────────────

class TestTrack(unittest.TestCase):
    def setUp(self):
        from src.tracking.deepsort_tracker import Track
        self.track = Track(
            track_id=42,
            bbox=[50.0, 100.0, 150.0, 250.0],
            class_id=2,
            class_name="car",
            confidence=0.9,
            frame_idx=10,
        )

    def test_center(self):
        cx, cy = self.track.center
        self.assertAlmostEqual(cx, 100.0)
        self.assertAlmostEqual(cy, 175.0)

    def test_bottom_center(self):
        bx, by = self.track.bottom_center
        self.assertAlmostEqual(bx, 100.0)
        self.assertAlmostEqual(by, 250.0)

    def test_to_dict_keys(self):
        d = self.track.to_dict()
        required_keys = ["track_id", "frame_idx", "class_id", "class_name",
                        "confidence", "x1", "y1", "x2", "y2", "cx", "cy"]
        for key in required_keys:
            self.assertIn(key, d)


# ─────────────────────────────────────────────────────────────────────────────
# Test: Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureExtractor(unittest.TestCase):
    def setUp(self):
        from src.features.feature_extractor import FeatureExtractor
        self.fe = FeatureExtractor(fps=25.0, pixels_per_meter=8.0, min_track_length=3)

    def _make_track(self, track_id, cx, cy, frame_idx):
        from src.tracking.deepsort_tracker import Track
        return Track(
            track_id=track_id,
            bbox=[cx - 20, cy - 30, cx + 20, cy + 30],
            class_id=2,
            class_name="car",
            confidence=0.9,
            frame_idx=frame_idx,
        )

    def test_speed_increases_with_displacement(self):
        """A faster-moving object should yield higher speed."""
        # Slow object: moves 5px per frame
        for i in range(10):
            track_slow = self._make_track(1, 100 + i * 5, 200, i)
            self.fe.update([track_slow])

        # Fast object: moves 30px per frame
        fe2 = self.fe.__class__(fps=25.0, pixels_per_meter=8.0, min_track_length=3)
        for i in range(10):
            track_fast = self._make_track(2, 100 + i * 30, 200, i)
            fe2.update([track_fast])

        df_slow = self.fe.to_dataframe()
        df_fast = fe2.to_dataframe()

        avg_slow = df_slow["speed_smooth_kmh"].mean()
        avg_fast = df_fast["speed_smooth_kmh"].mean()
        self.assertGreater(avg_fast, avg_slow)

    def test_to_dataframe_columns(self):
        """Output DataFrame must contain expected feature columns."""
        for i in range(5):
            t = self._make_track(3, 200 + i * 10, 300, i)
            self.fe.update([t])

        df = self.fe.to_dataframe()
        expected = ["track_id", "frame_idx", "speed_kmh", "direction_deg",
                   "lateral_deviation_px", "local_density"]
        for col in expected:
            self.assertIn(col, df.columns, f"Missing column: {col}")

    def test_local_density_counts_neighbors(self):
        """Density should reflect number of nearby objects."""
        from src.features.feature_extractor import FeatureExtractor
        all_centers = [(100, 100), (110, 110), (120, 120), (500, 500)]
        density = FeatureExtractor._compute_local_density(100, 100, all_centers, radius_px=50.0)
        self.assertEqual(density, 2)  # (110,110) and (120,120) within 50px; (500,500) is not

    def test_curvature_straight_line(self):
        """Straight-line trajectory should have near-zero curvature."""
        from src.features.feature_extractor import FeatureExtractor, TrackStateBuffer
        buf = TrackStateBuffer(99)
        for i in range(10):
            buf.positions.append((float(i * 10), 100.0))  # Perfectly horizontal
        curvature = FeatureExtractor._compute_curvature(buf)
        self.assertAlmostEqual(curvature, 0.0, places=5)


# ─────────────────────────────────────────────────────────────────────────────
# Test: Anomaly detection rules
# ─────────────────────────────────────────────────────────────────────────────

class TestAnomalyDetector(unittest.TestCase):
    def setUp(self):
        from src.anomaly.anomaly_detector import AnomalyDetector
        self.detector = AnomalyDetector(dominant_flow=0.0)

    def _base_feat(self, **overrides) -> dict:
        feat = {
            "track_id": 1,
            "frame_idx": 100,
            "class_id": 2,
            "class_name": "car",
            "cx": 300.0, "cy": 400.0,
            "speed_kmh": 50.0,
            "speed_smooth_kmh": 50.0,
            "acceleration_kmh_s": 0.0,
            "direction_deg": 0.0,
            "direction_smooth_deg": 0.0,
            "lateral_deviation_px": 0.0,
            "local_density": 0,
            "curvature": 0.0,
            "track_length": 20,
            "is_valid": True,
        }
        feat.update(overrides)
        return feat

    def test_wrong_way_detected(self):
        """Object moving opposite to traffic flow (180°) → wrong-way anomaly."""
        feat = self._base_feat(direction_smooth_deg=180.0, speed_smooth_kmh=40.0)
        event = self.detector._check_wrong_way(feat)
        self.assertIsNotNone(event)
        self.assertEqual(event.anomaly_type.value, "wrong_way_driving")

    def test_wrong_way_not_triggered_for_aligned(self):
        """Object moving with traffic (0°) → no wrong-way anomaly."""
        feat = self._base_feat(direction_smooth_deg=10.0, speed_smooth_kmh=40.0)
        event = self.detector._check_wrong_way(feat)
        self.assertIsNone(event)

    def test_sudden_stop_detected(self):
        """Large deceleration → sudden stop anomaly."""
        feat = self._base_feat(acceleration_kmh_s=-50.0)
        event = self.detector._check_sudden_stop(feat)
        self.assertIsNotNone(event)
        self.assertEqual(event.anomaly_type.value, "sudden_stopping")

    def test_speeding_detected(self):
        """Speed above threshold → abnormal speed anomaly."""
        feat = self._base_feat(speed_smooth_kmh=150.0)
        event = self.detector._check_abnormal_speed(feat)
        self.assertIsNotNone(event)
        self.assertEqual(event.anomaly_type.value, "abnormal_speed")

    def test_normal_speed_not_flagged(self):
        """Normal speed → no anomaly."""
        feat = self._base_feat(speed_smooth_kmh=60.0)
        event = self.detector._check_abnormal_speed(feat)
        self.assertIsNone(event)

    def test_crowd_gathering_detected(self):
        """High person density → crowd gathering anomaly."""
        feat = self._base_feat(class_name="person", local_density=12)
        event = self.detector._check_crowd_gathering(feat)
        self.assertIsNotNone(event)
        self.assertEqual(event.anomaly_type.value, "crowd_gathering")

    def test_lane_deviation_detected(self):
        """High lateral deviation → lane deviation anomaly."""
        feat = self._base_feat(lateral_deviation_px=80.0)
        event = self.detector._check_lane_deviation(feat)
        self.assertIsNotNone(event)
        self.assertEqual(event.anomaly_type.value, "lane_deviation")

    def test_isolation_forest_training(self):
        """Isolation Forest should train without errors on synthetic data."""
        np.random.seed(42)
        n = 100
        data = {
            "track_id": range(n),
            "frame_idx": range(n),
            "class_id": [2] * n,
            "class_name": ["car"] * n,
            "cx": np.random.uniform(0, 1280, n),
            "cy": np.random.uniform(0, 720, n),
            "speed_smooth_kmh": np.random.normal(50, 15, n),
            "acceleration_kmh_s": np.random.normal(0, 5, n),
            "direction_smooth_deg": np.random.uniform(0, 360, n),
            "lateral_deviation_px": np.abs(np.random.normal(0, 20, n)),
            "local_density": np.random.randint(0, 5, n),
            "curvature": np.abs(np.random.normal(0, 0.001, n)),
            "is_valid": [True] * n,
        }
        df = pd.DataFrame(data)
        self.detector.fit_isolation_forest(df)
        self.assertTrue(self.detector._is_trained)

    def test_anomaly_event_to_dict(self):
        """AnomalyEvent.to_dict() should return expected keys."""
        from src.anomaly.anomaly_detector import AnomalyEvent, AnomalyType
        event = AnomalyEvent(
            track_id=5,
            frame_idx=200,
            anomaly_type=AnomalyType.WRONG_WAY,
            severity=0.75,
            description="Test",
        )
        d = event.to_dict()
        self.assertIn("anomaly_type", d)
        self.assertIn("severity", d)
        self.assertEqual(d["track_id"], 5)


# ─────────────────────────────────────────────────────────────────────────────
# Test: Config loader
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigLoader(unittest.TestCase):
    def test_get_nested_existing_key(self):
        from src.utils.config_loader import get_nested
        config = {"a": {"b": {"c": 42}}}
        self.assertEqual(get_nested(config, "a", "b", "c"), 42)

    def test_get_nested_missing_key_returns_default(self):
        from src.utils.config_loader import get_nested
        config = {"a": {}}
        self.assertEqual(get_nested(config, "a", "b", "c", default="MISSING"), "MISSING")

    def test_get_nested_type_mismatch_returns_default(self):
        from src.utils.config_loader import get_nested
        config = {"a": 42}
        self.assertEqual(get_nested(config, "a", "b", default=None), None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
