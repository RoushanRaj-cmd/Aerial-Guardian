"""Trajectory kinematics and decaying traffic density heatmap analytics."""

from collections import defaultdict
from typing import DefaultDict, List, Tuple

import numpy as np


class TrajectoryAnalytics:
    """Maintains smoothed track histories and estimates ego-motion-compensated speed."""

    def __init__(
        self,
        fps: float = 30.0,
        max_tail_length: int = 15,
        max_jump_px_per_frame: float = 150.0,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = fps
        self.max_tail_length = max_tail_length
        self.max_jump_px_per_frame = max_jump_px_per_frame
        self._history: DefaultDict[int, List[Tuple[int, int]]] = defaultdict(list)

    def update(self, track_id: int, center: Tuple[int, int]) -> Tuple[float, List[Tuple[int, int]]]:
        """Record a new track position and return (speed_px_per_sec, trajectory_points)."""
        track = self._history[track_id]
        cx, cy = int(center[0]), int(center[1])

        if track:
            last_x, last_y = track[-1]
            speed_px_per_frame = float(np.hypot(cx - last_x, cy - last_y))
            speed_px_per_sec = speed_px_per_frame * self.fps
            if speed_px_per_frame > self.max_jump_px_per_frame:
                track.clear()
        else:
            speed_px_per_sec = 0.0

        track.append((cx, cy))
        if len(track) > self.max_tail_length:
            track.pop(0)

        return speed_px_per_sec, list(track)

    def get_history(self, track_id: int) -> List[Tuple[int, int]]:
        """Return a copy of the stored trajectory for a track."""
        return list(self._history.get(track_id, []))


class TrafficHeatmap:
    """Persistent spatial density map with exponential thermal decay."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        decay: float = 0.80,
        radius: int = 12,
        alpha: float = 0.40,
    ) -> None:
        self.width = width
        self.height = height
        self.decay = decay
        self.radius = radius
        self.alpha = alpha
        self.layer = np.zeros((height, width), dtype=np.float32)

    def add_point(self, x: int, y: int, intensity: float = 255.0) -> None:
        """Stamp a circular hot spot onto the heatmap buffer."""
        ix, iy = int(x), int(y)
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return

        y_min = max(0, iy - self.radius)
        y_max = min(self.height, iy + self.radius + 1)
        x_min = max(0, ix - self.radius)
        x_max = min(self.width, ix + self.radius + 1)

        yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
        mask = (xx - ix) ** 2 + (yy - iy) ** 2 <= self.radius**2
        region = self.layer[y_min:y_max, x_min:x_max]
        region[mask] = intensity

    def step_decay(self) -> None:
        """Apply one frame of exponential cooling."""
        self.layer *= self.decay

    def render_overlay(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Blend active heatmap pixels onto a BGR frame using OpenCV JET colormap."""
        import cv2

        heatmap_norm = np.clip(self.layer, 0, 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        active_mask = heatmap_norm > 0

        blended = frame_bgr.copy()
        if np.any(active_mask):
            blended[active_mask] = (
                blended[active_mask] * (1.0 - self.alpha)
                + heatmap_color[active_mask] * self.alpha
            ).astype(np.uint8)
        return blended
