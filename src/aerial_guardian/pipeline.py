"""End-to-end UAV multi-object tracking pipeline with interleaved inference."""

import glob
import logging
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

from aerial_guardian.analytics import TrafficHeatmap, TrajectoryAnalytics
from aerial_guardian.config import PipelineConfig
from aerial_guardian.detector import load_detection_model, sahi_to_norfair

logger = logging.getLogger(__name__)


class AerialTrackingPipeline:
    """Runs SAHI detection, Kalman interpolation, and homography ego-motion anchoring."""

    def __init__(self, config: PipelineConfig, detection_model=None) -> None:
        self.config = config
        self.detection_model = detection_model or load_detection_model(config)

    def _create_tracker(self):
        from norfair import Tracker

        return Tracker(
            distance_function="mean_euclidean",
            distance_threshold=self.config.distance_threshold,
            hit_counter_max=self.config.hit_counter_max,
            past_detections_length=self.config.past_detections_length,
        )

    def _create_motion_estimator(self):
        from norfair.camera_motion import HomographyTransformationGetter, MotionEstimator

        return MotionEstimator(
            max_points=500,
            min_distance=15,
            transformations_getter=HomographyTransformationGetter(),
        )

    def process_sequence(self, seq_dir: Path, output_video: Path) -> dict:
        """Process a directory of sequential JPG frames and write an annotated MP4."""
        from sahi.predict import get_sliced_prediction

        frames = sorted(glob.glob(str(seq_dir / "*.jpg")))
        if not frames:
            raise FileNotFoundError(f"No .jpg frames found in '{seq_dir}'")

        output_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.config.fps,
            (self.config.frame_width, self.config.frame_height),
        )

        tracker = self._create_tracker()
        motion_estimator = self._create_motion_estimator()
        trajectories = TrajectoryAnalytics(
            fps=self.config.fps,
            max_tail_length=self.config.max_tail_length,
            max_jump_px_per_frame=self.config.max_jump_px_per_frame,
        )
        heatmap = TrafficHeatmap(
            width=self.config.frame_width,
            height=self.config.frame_height,
            decay=self.config.heatmap_decay,
            radius=self.config.heatmap_radius,
            alpha=self.config.heatmap_alpha,
        )

        processed = 0
        t_start_seq = time.perf_counter()

        try:
            for idx, frame_path in enumerate(frames):
                frame = cv2.imread(frame_path)
                if frame is None:
                    continue

                t0 = time.perf_counter()
                frame_resized = cv2.resize(
                    frame, (self.config.frame_width, self.config.frame_height)
                )
                coord_transformations = motion_estimator.update(frame_resized)

                if idx % self.config.inference_interval == 0:
                    result = get_sliced_prediction(
                        frame_resized,
                        self.detection_model,
                        slice_height=self.config.slice_height,
                        slice_width=self.config.slice_width,
                        overlap_height_ratio=self.config.overlap_height_ratio,
                        overlap_width_ratio=self.config.overlap_width_ratio,
                        verbose=0,
                    )
                    detections = sahi_to_norfair(
                        result.object_prediction_list, self.config.target_classes
                    )
                    tracked_objects = tracker.update(
                        detections=detections,
                        coord_transformations=coord_transformations,
                    )
                else:
                    tracked_objects = tracker.update(
                        detections=[],
                        coord_transformations=coord_transformations,
                    )
                    # Offset Norfair's missed-frame hit counter penalty during skipped frames.
                    for obj in tracker.tracked_objects:
                        obj.hit_counter += 1

                annotated = self._annotate_frame(
                    frame_resized, tracked_objects, trajectories, heatmap, t0
                )
                writer.write(annotated)
                processed += 1

                if not self.config.headless:
                    cv2.imshow("Aerial Guardian", cv2.resize(annotated, (800, 600)))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Stopped early by user input.")
                        break
        finally:
            writer.release()
            if not self.config.headless:
                cv2.destroyAllWindows()

        elapsed = max(time.perf_counter() - t_start_seq, 1e-6)
        return {
            "sequence": seq_dir.name,
            "frames_processed": processed,
            "avg_fps": round(processed / elapsed, 2),
            "output_path": str(output_video),
        }

    def _annotate_frame(
        self,
        frame_resized: np.ndarray,
        tracked_objects: list,
        trajectories: TrajectoryAnalytics,
        heatmap: TrafficHeatmap,
        frame_start: float,
    ) -> np.ndarray:
        annotated = frame_resized.copy()

        for tracked_obj in tracked_objects:
            if tracked_obj.last_detection is None:
                continue

            track_id = int(tracked_obj.id)
            x1_raw, y1_raw, x2_raw, y2_raw = tracked_obj.last_detection.data["bbox"]
            w = x2_raw - x1_raw
            h = y2_raw - y1_raw

            est_x, est_y = tracked_obj.estimate[0]
            x1 = int(est_x - w / 2)
            y1 = int(est_y - h / 2)
            x2 = int(est_x + w / 2)
            y2 = int(est_y + h / 2)
            cx, cy = int(est_x), int(est_y)

            speed_px_per_sec, tail = trajectories.update(track_id, (cx, cy))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(
                annotated,
                f"ID: {track_id} | {speed_px_per_sec:.0f} px/s",
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2,
            )

            heatmap.add_point(cx, cy)
            if len(tail) > 1:
                pts = np.array(tail, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=(0, 255, 255), thickness=2)

        heatmap.step_decay()
        annotated = heatmap.render_overlay(annotated)

        frame_time = max(time.perf_counter() - frame_start, 1e-6)
        fps = 1.0 / frame_time
        cv2.putText(
            annotated,
            f"CPU FPS: {fps:.1f} (Interleaved SAHI + Norfair)",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            annotated,
            f"720p SAHI (1 in {self.config.inference_interval} frames) + Kalman + Homography CMC",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
        return annotated

    def process_directory(self, sequences_root: Path, output_dir: Path) -> List[dict]:
        """Run tracking over every sequence subdirectory under sequences_root."""
        if not sequences_root.exists():
            raise FileNotFoundError(f"Sequences directory not found: '{sequences_root}'")

        summaries: List[dict] = []
        for seq_dir in sorted(p for p in sequences_root.iterdir() if p.is_dir()):
            if not list(seq_dir.glob("*.jpg")):
                continue
            out_file = output_dir / f"sahi_output_{seq_dir.name}.mp4"
            logger.info("Processing sequence: %s", seq_dir.name)
            summaries.append(self.process_sequence(seq_dir, out_file))
        return summaries
