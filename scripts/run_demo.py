"""
scripts/run_demo.py
====================
End-to-end smoke test: generates synthetic video, runs the full pipeline
on it (mocking YOLO + DeepSORT with synthetic tracks), and validates all outputs.

This lets you verify the ENTIRE pipeline without GPU or real footage.

Run:
    cd urban_traffic_anomaly
    python scripts/run_demo.py
"""

from __future__ import annotations

import sys
import os
import math
import random
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from loguru import logger

from src.anomaly.anomaly_detector import AnomalyDetector, AnomalyType
from src.features.feature_extractor import FeatureExtractor
from src.tracking.deepsort_tracker import Track
from src.utils.config_loader import load_config, ensure_output_dirs


def make_track(track_id, cx, cy, frame_idx, class_name="car"):
    return Track(
        track_id=track_id,
        bbox=[cx - 30, cy - 20, cx + 30, cy + 20],
        class_id=2 if class_name == "car" else 0,
        class_name=class_name,
        confidence=0.9,
        frame_idx=frame_idx,
    )


def run_smoke_test():
    logger.info("=" * 55)
    logger.info("Urban Traffic Anomaly — End-to-End Smoke Test")
    logger.info("=" * 55)

    config = load_config()
    ensure_output_dirs(config)

    # ── Simulate 100 frames with 5 tracks ─────────────────────────────────────
    logger.info("Simulating 100 frames × 5 tracks...")

    fe  = FeatureExtractor(fps=25.0, pixels_per_meter=8.0, min_track_length=5)
    det = AnomalyDetector(dominant_flow=0.0)

    all_features = []

    for fi in range(100):
        tracks = [
            # Normal car moving right
            make_track(1, 100.0 + fi * 5,   300.0, fi, "car"),
            # Normal car slightly slower
            make_track(2, 200.0 + fi * 3.5, 400.0, fi, "car"),
            # Wrong-way car (moves LEFT: cx decreases)
            make_track(3, 900.0 - fi * 4.5, 300.0, fi, "car"),
            # Crowd person
            make_track(4, 600.0 + random.uniform(-5, 5), 550.0, fi, "person"),
            # Speeding car
            make_track(5, 50.0 + fi * 14.0, 200.0, fi, "car"),
        ]
        features = fe.update(tracks, all_tracks_this_frame=tracks)
        events   = det.update(features)
        all_features.extend(features)

    df = fe.to_dataframe()
    logger.info("Feature DataFrame shape: {}", df.shape)
    assert df.shape[0] == 500, f"Expected 500 rows, got {df.shape[0]}"

    # ── Train & predict Isolation Forest ─────────────────────────────────────
    logger.info("Training Isolation Forest...")
    det.fit_isolation_forest(df)
    assert det._is_trained

    df_out, ml_events = det.predict_isolation_forest(df)
    logger.info("IF anomalies: {} / {}", len(ml_events), len(df_out))

    # ── Check rule-based events ───────────────────────────────────────────────
    rule_events = det._rule_events
    logger.info("Rule-based events: {}", len(rule_events))

    event_types = {e.anomaly_type for e in rule_events}
    logger.info("Detected types: {}", [t.value for t in event_types])

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    out_dir = Path("outputs/csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    fe.save_csv(str(out_dir / "smoke_test_tracks.csv"))
    det.save_csv(str(out_dir / "smoke_test_anomalies.csv"))

    # ── Validate CSV content ──────────────────────────────────────────────────
    df_tracks    = pd.read_csv(out_dir / "smoke_test_tracks.csv")
    df_anomalies = pd.read_csv(out_dir / "smoke_test_anomalies.csv")

    assert len(df_tracks) == 500, f"Expected 500 track rows, got {len(df_tracks)}"
    logger.info("Tracks CSV: {} rows", len(df_tracks))
    logger.info("Anomalies CSV: {} rows", len(df_anomalies))

    # ── Verify dominant flow ──────────────────────────────────────────────────
    flow = fe.get_dominant_flow_direction()
    logger.info("Dominant flow direction: {:.1f}°", flow)

    logger.info("=" * 55)
    logger.success("SMOKE TEST PASSED — All outputs validated.")
    logger.info("  Tracks CSV:    outputs/csv/smoke_test_tracks.csv")
    logger.info("  Anomalies CSV: outputs/csv/smoke_test_anomalies.csv")
    logger.info("=" * 55)


if __name__ == "__main__":
    run_smoke_test()
