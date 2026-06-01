from typing import Optional, Tuple

import cv2
import numpy as np


class CameraMovementEstimator:
    """
    Estimates camera pan/tilt each frame via Lucas-Kanade optical flow on field
    features. Used to remove camera motion from player positions before computing
    speed, so reported km/h reflects actual player movement.
    """

    _LK_PARAMS = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )
    MIN_MOVEMENT_PX = 2.0

    def __init__(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        # Mask focuses on centre field, ignores scoreboard/crowd at edges
        self._mask = np.zeros((h, w), dtype=np.uint8)
        self._mask[int(h * 0.25):int(h * 0.75), int(w * 0.1):int(w * 0.9)] = 255
        self._prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._prev_pts = self._detect(self._prev_gray)

    def _detect(self, gray: np.ndarray) -> Optional[np.ndarray]:
        return cv2.goodFeaturesToTrack(
            gray, maxCorners=150, qualityLevel=0.3, minDistance=3, mask=self._mask
        )

    def update(self, frame: np.ndarray) -> Tuple[float, float]:
        """Return (dx, dy) camera displacement in pixels since the last call."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dx, dy = 0.0, 0.0

        if self._prev_pts is not None and len(self._prev_pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None, **self._LK_PARAMS
            )
            if next_pts is not None and status is not None:
                good_prev = self._prev_pts[status.flatten() == 1].reshape(-1, 2)
                good_next = next_pts[status.flatten() == 1].reshape(-1, 2)
                if len(good_prev) > 0:
                    disp = good_next - good_prev
                    dists = np.linalg.norm(disp, axis=1)
                    # Use median of points that moved more than the threshold —
                    # avoids a single outlier dominating the estimate
                    moving = dists > self.MIN_MOVEMENT_PX
                    if moving.sum() > 0:
                        dx = float(np.median(disp[moving, 0]))
                        dy = float(np.median(disp[moving, 1]))

        self._prev_gray = gray
        self._prev_pts = self._detect(gray)
        return dx, dy
