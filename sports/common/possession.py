from typing import List, Optional, Tuple

import cv2
import numpy as np


class PossessionTracker:
    """
    Assigns ball possession each frame to the nearest player within MAX_DIST_PX
    (foot-to-ball pixel distance). Accumulates team ball-control percentages.
    """

    MAX_DIST_PX = 70

    def __init__(self):
        self._team_frames = [0, 0]
        self.possessing_tid: int = -1

    def update(
        self,
        ball_xy: Optional[np.ndarray],
        players_foot_xy: np.ndarray,
        tracker_ids: np.ndarray,
        team_ids: np.ndarray,
    ) -> int:
        """
        Returns tracker_id of the player currently in possession, or -1.
        ball_xy: (2,) pixel coords of ball centre, or None.
        players_foot_xy: (N, 2) pixel coords of player feet.
        tracker_ids: (N,) integer tracker IDs aligned with players_foot_xy.
        team_ids: (N,) team index (0 or 1) aligned with players_foot_xy.
        """
        self.possessing_tid = -1
        if ball_xy is None or len(players_foot_xy) == 0:
            return -1

        dists = np.linalg.norm(players_foot_xy - ball_xy, axis=1)
        nearest = int(np.argmin(dists))

        if dists[nearest] <= self.MAX_DIST_PX:
            self.possessing_tid = int(tracker_ids[nearest])
            team = int(team_ids[nearest])
            if team in (0, 1):
                self._team_frames[team] += 1

        return self.possessing_tid

    def get_possession_pcts(self) -> Tuple[float, float]:
        total = sum(self._team_frames)
        if total == 0:
            return 50.0, 50.0
        return (100.0 * self._team_frames[0] / total,
                100.0 * self._team_frames[1] / total)

    def draw(self, frame: np.ndarray, team_hex_colors: List[str]) -> np.ndarray:
        """Draws a possession bar centred at the top of the frame."""
        h, w = frame.shape[:2]
        t0_pct, t1_pct = self.get_possession_pcts()  # returns 50/50 until data exists

        bar_w, bar_h = 400, 28
        x0 = (w - bar_w) // 2
        y0 = 15

        def hex_to_bgr(s: str) -> Tuple[int, int, int]:
            s = s.lstrip('#')
            r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
            return (b, g, r)

        c0 = hex_to_bgr(team_hex_colors[0])
        c1 = hex_to_bgr(team_hex_colors[1])

        # Semi-transparent dark backdrop
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0 - 3, y0 - 3), (x0 + bar_w + 3, y0 + bar_h + 3),
                      (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        t0_w = int(bar_w * t0_pct / 100)
        cv2.rectangle(frame, (x0, y0), (x0 + t0_w, y0 + bar_h), c0, -1)
        cv2.rectangle(frame, (x0 + t0_w, y0), (x0 + bar_w, y0 + bar_h), c1, -1)
        cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (220, 220, 220), 1)

        cv2.putText(frame, f"{t0_pct:.0f}%",
                    (x0 + 6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"{t1_pct:.0f}%",
                    (x0 + bar_w - 54, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
        return frame
