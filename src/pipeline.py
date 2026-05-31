"""
src/pipeline.py
================
Main inference pipeline orchestrator.

Wires together all components in the correct order:
  VideoReader -> YOLODetector -> DeepSORTTracker -> FeatureExtractor
  -> AnomalyDetector (rule-based, per-frame) -> FrameAnnotator -> VideoWriter

Post-processing (after all frames):
  -> IsolationForest.fit() -> IsolationForest.predict() -> CSV export

This is the single entry point for video processing logic.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from tqdm import tqdm

from src.anomaly.anomaly_detector import AnomalyDetector, AnomalyEvent
from src.detection.yolo_detector import YOLODetector
from src.features.feature_extractor import FeatureExtractor
from src.tracking.deepsort_tracker import DeepSORTTracker
from src.utils.config_loader import ensure_output_dirs, load_config, resolve_path
from src.utils.logger import setup_logger
from src.utils.video_utils import VideoReader, VideoWriter
from src.visualization.frame_annotator import FrameAnnotator


class TrafficAnomalyPipeline:
    """
    End-to-end traffic anomaly detection pipeline.

    Lifecycle:
      1. __init__  — Load config, instantiate all components.
      2. process_video() — Run full inference; save all outputs.

    Args:
        config_path: Path to YAML config. Defaults to config/config.yaml.
        verbose:     Enable DEBUG logging.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        verbose: bool = False,
    ) -> None:
        self.config = load_config(config_path)
        ensure_output_dirs(self.config)

        log_level = "DEBUG" if verbose else self.config.get("logging", {}).get("level", "INFO")
        setup_logger(
            log_dir=str(resolve_path(self.config, "logs")),
            level=log_level,
        )
        logger.info("=" * 60)
        logger.info("Urban Traffic Anomaly Detection Pipeline v1.0")
        logger.info("=" * 60)

        logger.info("Initialising pipeline components...")
        self.detector  = YOLODetector.from_config(self.config)
        self.tracker   = DeepSORTTracker.from_config(self.config)
        self.extractor = FeatureExtractor.from_config(self.config)

        vcfg = self.config.get("video", {})
        self.annotator = FrameAnnotator(
            draw_tracks    = vcfg.get("draw_tracks",    True),
            draw_trails    = True,
            draw_speed     = vcfg.get("draw_speed",     True),
            draw_anomalies = vcfg.get("draw_anomalies", True),
            trail_length   = vcfg.get("track_history_len", 30),
        )
        self.anomaly_detector: Optional[AnomalyDetector] = None
        logger.success("All components initialised.")

    # ── Main processing entry point ───────────────────────────────────────────

    def process_video(
        self,
        input_path: str,
        output_video_path: Optional[str] = None,
        skip_frames: int = 0,
    ) -> Dict:
        """
        Run the full pipeline on a dashcam video file.

        Processing phases:
          Phase 1 — Per-frame: detect -> track -> feature extract -> rule anomalies -> annotate
          Phase 2 — Post:      train Isolation Forest -> ML anomaly predict
          Phase 3 —            write annotated video
          Phase 4 —            export CSVs + model

        Args:
            input_path:        Path to input video.
            output_video_path: Optional custom output path.
            skip_frames:       0 = every frame; 1 = every other frame; etc.

        Returns:
            Summary dict with all output paths and statistics.
        """
        stem = Path(input_path).stem

        # ── Auto-generate output paths ─────────────────────────────────────────
        if output_video_path is None:
            output_video_path = str(
                resolve_path(self.config, "outputs_videos") / f"{stem}_annotated.mp4"
            )
        csv_tracks    = str(resolve_path(self.config, "outputs_csv") / f"{stem}_tracks.csv")
        csv_anomalies = str(resolve_path(self.config, "outputs_csv") / f"{stem}_anomalies.csv")
        model_path    = str(resolve_path(self.config, "models_custom") / f"{stem}_model.pkl")

        logger.info("Input:  {}", input_path)
        logger.info("Output: {}", output_video_path)

        start = time.perf_counter()

        # ── Phase 1: per-frame processing ─────────────────────────────────────
        logger.info("[Phase 1] Detection → Tracking → Features → Rule Anomalies")

        self.anomaly_detector = AnomalyDetector.from_config(self.config, dominant_flow=0.0)
        all_rule_events: List[AnomalyEvent] = []
        annotated_frames: List[np.ndarray]  = []
        max_track_id = 0
        fps = 25.0

        with VideoReader(input_path) as reader:
            fps = reader.fps or 25.0
            self.extractor.fps = fps
            metadata = reader.metadata

            pbar = tqdm(
                total=reader.total_frames,
                desc="Processing",
                unit="fr",
                dynamic_ncols=True,
            )

            for frame_idx, frame in reader.frames(skip_frames=skip_frames):
                # 1a. Detect
                detections = self.detector.detect(frame)

                # 1b. Track
                tracks = self.tracker.update(detections, frame)
                if tracks:
                    max_track_id = max(max_track_id, max(int(t.track_id) for t in tracks))

                # 1c. Features
                features = self.extractor.update(tracks, all_tracks_this_frame=tracks)

                # 1d. Rule-based anomalies
                frame_anomalies = self.anomaly_detector.update(features)
                all_rule_events.extend(frame_anomalies)

                # 1e. Build feature_map for annotation
                feat_map = {f["track_id"]: f for f in features}

                # 1f. Annotate
                ann = self.annotator.annotate(
                    frame=frame,
                    tracks=tracks,
                    anomaly_events=frame_anomalies,
                    track_histories=self.tracker.get_all_history(),
                    feature_map=feat_map,
                    frame_idx=frame_idx,
                )
                annotated_frames.append(ann)
                pbar.update(skip_frames + 1)

            pbar.close()

        logger.success("[Phase 1] Done. {} frames processed.", len(annotated_frames))

        # ── Phase 2: Isolation Forest ─────────────────────────────────────────
        logger.info("[Phase 2] Training Isolation Forest...")
        feature_df = self.extractor.to_dataframe()
        ml_events: List[AnomalyEvent] = []

        if not feature_df.empty:
            dominant = self.extractor.get_dominant_flow_direction()
            logger.info("Dominant flow direction: {:.1f}°", dominant)
            # Re-init with correct dominant flow; preserve rule events
            saved_rule_events = list(self.anomaly_detector._rule_events)
            self.anomaly_detector = AnomalyDetector.from_config(
                self.config, dominant_flow=dominant
            )
            self.anomaly_detector._rule_events = saved_rule_events

            self.anomaly_detector.fit_isolation_forest(feature_df)
            feature_df, ml_events = self.anomaly_detector.predict_isolation_forest(feature_df)
            self.anomaly_detector.save_model(model_path)
        else:
            logger.warning("No features collected; skipping Isolation Forest.")

        logger.success("[Phase 2] Done. {} ML anomalies.", len(ml_events))

        # ── Phase 3: Write video ───────────────────────────────────────────────
        logger.info("[Phase 3] Writing annotated video...")
        if annotated_frames:
            h, w = annotated_frames[0].shape[:2]
            with VideoWriter(output_video_path, fps=fps, width=w, height=h) as vw:
                for frm in tqdm(annotated_frames, desc="Writing", unit="fr"):
                    vw.write(frm)
        logger.success("[Phase 3] Done: {}", output_video_path)

        # ── Phase 4: CSV export ────────────────────────────────────────────────
        logger.info("[Phase 4] Exporting CSVs...")
        self.extractor.save_csv(csv_tracks)
        self.anomaly_detector.save_csv(csv_anomalies)
        logger.success("[Phase 4] Done.")

        elapsed = time.perf_counter() - start
        all_events = self.anomaly_detector.all_events()

        summary = {
            "input_video":          input_path,
            "output_video":         output_video_path,
            "csv_tracks":           csv_tracks,
            "csv_anomalies":        csv_anomalies,
            "anomaly_model":        model_path,
            "frames_processed":     len(annotated_frames),
            "fps_throughput":       round(len(annotated_frames) / max(elapsed, 1e-3), 2),
            "unique_tracks":        max_track_id,
            "rule_anomalies":       len(all_rule_events),
            "ml_anomalies":         len(ml_events),
            "total_anomalies":      len(all_events),
            "processing_time_sec":  round(elapsed, 2),
            "video_fps":            fps,
            "video_metadata":       metadata,
        }

        logger.info("=" * 60)
        logger.info("COMPLETE | frames={} | tracks={} | anomalies={} | {:.1f}s",
                    summary["frames_processed"], max_track_id,
                    len(all_events), elapsed)
        logger.info("=" * 60)
        return summary


# ── Convenience wrapper ───────────────────────────────────────────────────────

def run_pipeline(
    input_video: str,
    config_path: Optional[str] = None,
    output_video: Optional[str] = None,
    skip_frames: int = 0,
    verbose: bool = False,
) -> Dict:
    """
    One-shot wrapper: create pipeline and process one video.

    Args:
        input_video:  Path to input dashcam video.
        config_path:  Optional config YAML override.
        output_video: Optional output video path.
        skip_frames:  0=every frame; 1=every other; etc.
        verbose:      Enable DEBUG logging.

    Returns:
        Summary dict from TrafficAnomalyPipeline.process_video().
    """
    pipeline = TrafficAnomalyPipeline(config_path=config_path, verbose=verbose)
    return pipeline.process_video(
        input_path=input_video,
        output_video_path=output_video,
        skip_frames=skip_frames,
    )
