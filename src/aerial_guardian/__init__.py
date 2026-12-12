"""Edge-optimized multi-object tracking pipeline for high-altitude UAV imagery."""

from aerial_guardian.analytics import TrafficHeatmap, TrajectoryAnalytics
from aerial_guardian.config import PipelineConfig

__all__ = ["PipelineConfig", "TrafficHeatmap", "TrajectoryAnalytics"]
__version__ = "1.0.0"
