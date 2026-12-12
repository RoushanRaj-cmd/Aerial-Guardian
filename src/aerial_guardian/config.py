"""Configuration dataclasses for the Aerial Guardian tracking pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# COCO classes relevant to aerial surveillance:
# 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
DEFAULT_TARGET_CLASSES: Tuple[int, ...] = (0, 1, 2, 3, 5, 7)


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime parameters for sliced detection, tracking, and telemetry."""

    model_path: Path = Path("models/yolo11n.onnx")
    model_type: str = "yolov8"
    device: str = "cpu"
    confidence_threshold: float = 0.45

    frame_width: int = 1280
    frame_height: int = 720
    fps: float = 30.0

    slice_width: int = 640
    slice_height: int = 640
    overlap_width_ratio: float = 0.0
    overlap_height_ratio: float = 0.0
    inference_interval: int = 4

    distance_threshold: float = 85.0
    hit_counter_max: int = 30
    past_detections_length: int = 10

    heatmap_decay: float = 0.80
    heatmap_radius: int = 12
    heatmap_alpha: float = 0.40
    max_tail_length: int = 15
    max_jump_px_per_frame: float = 150.0

    target_classes: Tuple[int, ...] = field(default_factory=lambda: DEFAULT_TARGET_CLASSES)
    headless: bool = True

    def __post_init__(self) -> None:
        if self.inference_interval < 1:
            raise ValueError("inference_interval must be >= 1")
        if not (0.0 < self.confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be in (0, 1]")
        if not (0.0 < self.heatmap_decay <= 1.0):
            raise ValueError("heatmap_decay must be in (0, 1]")
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
