"""Unit tests for config, trajectory kinematics, heatmap decay, and filtering."""

from types import SimpleNamespace

import numpy as np
import pytest

from aerial_guardian.analytics import TrafficHeatmap, TrajectoryAnalytics
from aerial_guardian.cli import build_parser
from aerial_guardian.config import PipelineConfig
from aerial_guardian.detector import extract_filtered_detections


def _fake_pred(class_id: int, bbox: tuple[float, float, float, float], score: float = 0.8):
    x1, y1, x2, y2 = bbox
    return SimpleNamespace(
        category=SimpleNamespace(id=class_id),
        bbox=SimpleNamespace(minx=x1, miny=y1, maxx=x2, maxy=y2),
        score=SimpleNamespace(value=score),
    )


def test_config_validation():
    cfg = PipelineConfig()
    assert cfg.frame_width == 1280
    assert cfg.frame_height == 720
    assert cfg.inference_interval == 4

    with pytest.raises(ValueError):
        PipelineConfig(inference_interval=0)

    with pytest.raises(ValueError):
        PipelineConfig(confidence_threshold=1.5)


def test_extract_filtered_detections():
    preds = [
        _fake_pred(0, (10, 20, 30, 60), 0.9),   # person -> keep
        _fake_pred(2, (100, 100, 140, 130), 0.7),  # car -> keep
        _fake_pred(16, (0, 0, 20, 20), 0.95),   # dog -> filter out
    ]
    filtered = extract_filtered_detections(preds)
    assert len(filtered) == 2
    assert filtered[0]["class_id"] == 0
    assert np.allclose(filtered[0]["center"], [[20.0, 40.0]])
    assert filtered[1]["class_id"] == 2
    assert np.allclose(filtered[1]["center"], [[120.0, 115.0]])


def test_trajectory_speed_and_glitch_reset():
    analytics = TrajectoryAnalytics(fps=30.0, max_tail_length=5, max_jump_px_per_frame=100.0)

    speed0, tail0 = analytics.update(1, (100, 100))
    assert speed0 == 0.0
    assert tail0 == [(100, 100)]

    # Move 3px right, 4px down -> distance = 5px -> 150 px/s at 30 FPS
    speed1, tail1 = analytics.update(1, (103, 104))
    assert np.isclose(speed1, 150.0)
    assert len(tail1) == 2

    # Sudden 500px jump should reset tail to prevent ghost lines
    _, tail2 = analytics.update(1, (603, 104))
    assert tail2 == [(603, 104)]

    # Tail length never exceeds max_tail_length
    for step in range(1, 10):
        _, tail = analytics.update(1, (603 + step, 104))
    assert len(tail) == 5


def test_heatmap_accumulation_and_decay():
    hm = TrafficHeatmap(width=100, height=100, decay=0.5, radius=4)
    hm.add_point(50, 50, intensity=200.0)
    assert hm.layer[50, 50] == 200.0
    assert hm.layer[0, 0] == 0.0

    # Out-of-bounds point should be safely ignored
    hm.add_point(500, 500, intensity=200.0)

    hm.step_decay()
    assert np.isclose(hm.layer[50, 50], 100.0)


def test_cli_parser_defaults():
    parser = build_parser()
    run_args = parser.parse_args(["run", "--interval", "2"])
    assert run_args.command == "run"
    assert run_args.interval == 2
    assert run_args.display is False

    exp_args = parser.parse_args(["export", "--formats", "onnx"])
    assert exp_args.command == "export"
    assert exp_args.formats == ["onnx"]
