"""SAHI sliced detection loader and Norfair format adapter."""

from typing import Iterable, List, Sequence

import numpy as np

from aerial_guardian.config import DEFAULT_TARGET_CLASSES, PipelineConfig


def extract_filtered_detections(
    sahi_predictions: Iterable,
    target_classes: Sequence[int] = DEFAULT_TARGET_CLASSES,
) -> List[dict]:
    """Filter SAHI ObjectPredictions to target classes and compute bbox centers."""
    allowed = set(target_classes)
    extracted: List[dict] = []

    for pred in sahi_predictions:
        class_id = int(pred.category.id)
        if class_id not in allowed:
            continue

        x1, y1, x2, y2 = (
            float(pred.bbox.minx),
            float(pred.bbox.miny),
            float(pred.bbox.maxx),
            float(pred.bbox.maxy),
        )
        extracted.append(
            {
                "center": np.array([[(x1 + x2) / 2.0, (y1 + y2) / 2.0]], dtype=np.float32),
                "score": np.array([float(pred.score.value)], dtype=np.float32),
                "bbox": (x1, y1, x2, y2),
                "class_id": class_id,
            }
        )
    return extracted


def sahi_to_norfair(
    sahi_predictions: Iterable,
    target_classes: Sequence[int] = DEFAULT_TARGET_CLASSES,
) -> list:
    """Convert SAHI ObjectPrediction list into Norfair Detection instances."""
    from norfair import Detection

    detections = []
    for item in extract_filtered_detections(sahi_predictions, target_classes):
        detections.append(
            Detection(
                points=item["center"],
                scores=item["score"],
                data={"bbox": item["bbox"], "class_id": item["class_id"]},
            )
        )
    return detections


def load_detection_model(config: PipelineConfig):
    """Initialize a SAHI AutoDetectionModel from the configured weights path."""
    if not config.model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{config.model_path}'. "
            "Run `aerial-guardian export --format onnx` first."
        )

    from sahi import AutoDetectionModel

    return AutoDetectionModel.from_pretrained(
        model_type=config.model_type,
        model_path=str(config.model_path),
        confidence_threshold=config.confidence_threshold,
        device=config.device,
    )
