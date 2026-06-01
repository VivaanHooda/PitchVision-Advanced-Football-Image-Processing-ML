from typing import Dict, List, Tuple

import numpy as np


class SpeedAndDistanceEstimator:
    """
    Tracks per-player speed (km/h) and cumulative distance (m) using
    camera-corrected, perspective-transformed world positions in cm
    (as produced by ViewTransformer mapped to SoccerPitchConfiguration vertices).
    """

    WINDOW_FRAMES = 10   # wider window = smoother speed readings
    MAX_STEP_M = 3.0     # ~108 km/h max per frame; ignores tracker-ID-reuse teleports
    MAX_SPEED_KMH = 38.0 # hard cap: no player exceeds ~38 km/h

    def __init__(self, fps: float = 25.0):
        self.fps = max(fps, 1.0)
        self._history: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        self._distances: Dict[int, float] = {}
        self._speeds: Dict[int, float] = {}
        self._frame_idx: int = 0

    def update(self, tracker_ids: np.ndarray, world_xy_cm: np.ndarray) -> None:
        """Update positions. world_xy_cm must be in centimetres (cm)."""
        self._frame_idx += 1
        for tid, xy in zip(tracker_ids, world_xy_cm):
            tid = int(tid)
            if np.any(np.isnan(xy)) or np.any(np.isinf(xy)):
                continue

            hist = self._history.setdefault(tid, [])

            if hist:
                _, last_xy = hist[-1]
                step_m = float(np.linalg.norm(xy - last_xy)) / 100.0
                if step_m < self.MAX_STEP_M:
                    self._distances[tid] = self._distances.get(tid, 0.0) + step_m

            hist.append((self._frame_idx, xy.copy()))

            if len(hist) >= self.WINDOW_FRAMES:
                old_fidx, old_xy = hist[-self.WINDOW_FRAMES]
                dist_m = float(np.linalg.norm(xy - old_xy)) / 100.0
                elapsed_s = (self._frame_idx - old_fidx) / self.fps
                if elapsed_s > 0:
                    self._speeds[tid] = min((dist_m / elapsed_s) * 3.6, self.MAX_SPEED_KMH)

    def get_speed(self, tid: int) -> float:
        """Returns last computed speed in km/h (0.0 if not yet available)."""
        return self._speeds.get(int(tid), 0.0)

    def get_distance(self, tid: int) -> float:
        """Returns cumulative distance in metres."""
        return self._distances.get(int(tid), 0.0)
