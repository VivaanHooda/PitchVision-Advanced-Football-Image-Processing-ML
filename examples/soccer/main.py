import argparse
import warnings
from enum import Enum
from typing import Iterator, List, Optional

import os
import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)

from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from sports.common.ball import BallTracker, BallAnnotator
from sports.common.camera_movement import CameraMovementEstimator
from sports.common.speed_distance import SpeedAndDistanceEstimator
from sports.common.team import TeamClassifier
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration

PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
PLAYER_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-player-detection.pt')
PITCH_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-pitch-detection.pt')
BALL_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-ball-detection.pt')

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

STRIDE = 60
PLAYER_IMGSZ = 640
PITCH_DETECTION_STRIDE = 4   # re-run pitch model every N frames
HOMOGRAPHY_ALPHA = 0.6       # blend weight for new homography (1.0 = no smoothing)
PROCESS_WIDTH = 1920          # downscale 4K → 1080p before all processing
DISPLAY_WIDTH = 1280          # cv2.imshow preview width
BALL_MIN_CONF = 0.3           # ignore low-confidence ball detections (reduces false positives)


def load_model(path: str, device: str) -> YOLO:
    model = YOLO(path).to(device=device)
    if device == 'mps':
        model.model.half()
    return model


def downscale(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_LINEAR)


CONFIG = SoccerPitchConfiguration()

COLORS = ['#FF1493', '#00BFFF', '#FF6347', '#FFD700']
VERTEX_LABEL_ANNOTATOR = sv.VertexLabelAnnotator(
    color=[sv.Color.from_hex(color) for color in CONFIG.colors],
    text_color=sv.Color.from_hex('#FFFFFF'),
    border_radius=5,
    text_thickness=1,
    text_scale=0.5,
    text_padding=5,
)
EDGE_ANNOTATOR = sv.EdgeAnnotator(
    color=sv.Color.from_hex('#FF1493'),
    thickness=2,
    edges=CONFIG.edges,
)
TRIANGLE_ANNOTATOR = sv.TriangleAnnotator(
    color=sv.Color.from_hex('#FFD700'),
    base=20,
    height=17,
)
BOX_ANNOTATOR = sv.BoxAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2
)
ELLIPSE_ANNOTATOR = sv.EllipseAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2
)
BOX_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
)
ELLIPSE_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
    text_position=sv.Position.BOTTOM_CENTER,
)


class Mode(Enum):
    PITCH_DETECTION = 'PITCH_DETECTION'
    PLAYER_DETECTION = 'PLAYER_DETECTION'
    BALL_DETECTION = 'BALL_DETECTION'
    PLAYER_TRACKING = 'PLAYER_TRACKING'
    TEAM_CLASSIFICATION = 'TEAM_CLASSIFICATION'
    RADAR = 'RADAR'


def get_crops(frame: np.ndarray, detections: sv.Detections) -> List[np.ndarray]:
    return [sv.crop_image(frame, xyxy) for xyxy in detections.xyxy]


def resolve_goalkeepers_team_id(
    players: sv.Detections,
    players_team_id: np.ndarray,
    goalkeepers: sv.Detections,
) -> np.ndarray:
    if len(goalkeepers) == 0:
        return np.array([], dtype=int)
    goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    goalkeepers_team_id = []
    for gk_xy in goalkeepers_xy:
        team_0_pts = players_xy[players_team_id == 0]
        team_1_pts = players_xy[players_team_id == 1]
        if len(team_0_pts) == 0 and len(team_1_pts) == 0:
            goalkeepers_team_id.append(0)
        elif len(team_0_pts) == 0:
            goalkeepers_team_id.append(1)
        elif len(team_1_pts) == 0:
            goalkeepers_team_id.append(0)
        else:
            d0 = np.linalg.norm(gk_xy - team_0_pts.mean(axis=0))
            d1 = np.linalg.norm(gk_xy - team_1_pts.mean(axis=0))
            goalkeepers_team_id.append(0 if d0 < d1 else 1)
    return np.array(goalkeepers_team_id, dtype=int)


def _build_transformer(keypoints: sv.KeyPoints) -> Optional[ViewTransformer]:
    xy = keypoints.xy[0]
    valid = (xy[:, 0] > 1) & (xy[:, 1] > 1)

    # Also filter by keypoint confidence when available (keep top-confidence detections)
    if keypoints.confidence is not None:
        conf = keypoints.confidence[0]
        conf_thresh = float(np.percentile(conf[valid], 25)) if valid.sum() > 0 else 0.0
        valid = valid & (conf >= conf_thresh)

    if valid.sum() < 6:  # need at least 6 well-distributed points for a reliable homography
        return None
    try:
        return ViewTransformer(
            source=xy[valid].astype(np.float32),
            target=np.array(CONFIG.vertices)[valid].astype(np.float32),
        )
    except ValueError:
        return None


def render_radar(
    detections: sv.Detections,
    transformer: ViewTransformer,
    color_lookup: np.ndarray,
    ball_world_xy: Optional[np.ndarray] = None,
) -> np.ndarray:
    xy = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
    transformed_xy = transformer.transform_points(points=xy)

    radar = draw_pitch(config=CONFIG)
    for i, color in enumerate(COLORS):
        radar = draw_points_on_pitch(
            config=CONFIG,
            xy=transformed_xy[color_lookup == i],
            face_color=sv.Color.from_hex(color),
            radius=20,
            pitch=radar,
        )

    if ball_world_xy is not None:
        radar = draw_points_on_pitch(
            config=CONFIG,
            xy=ball_world_xy[np.newaxis],
            face_color=sv.Color.from_hex('#FFFF00'),
            edge_color=sv.Color.BLACK,
            radius=12,
            pitch=radar,
        )
    return radar


def draw_distance_labels(
    frame: np.ndarray,
    detections: sv.Detections,
    speed_estimator: SpeedAndDistanceEstimator,
) -> np.ndarray:
    """Draw cumulative distance (m) in small text below each player."""
    if detections.tracker_id is None:
        return frame
    for tid, xyxy in zip(detections.tracker_id, detections.xyxy):
        dist = speed_estimator.get_distance(int(tid))
        if dist < 1.0:
            continue
        x = int((xyxy[0] + xyxy[2]) / 2) - 18
        y = int(xyxy[3]) + 24
        cv2.putText(frame, f"{dist:.0f}m", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Mode runners
# ---------------------------------------------------------------------------

def run_pitch_detection(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    pitch_detection_model = load_model(PITCH_DETECTION_MODEL_PATH, device)
    for frame in sv.get_video_frames_generator(source_path=source_video_path):
        result = pitch_detection_model(frame, verbose=False)[0]
        keypoints = sv.KeyPoints.from_ultralytics(result)
        annotated_frame = frame.copy()
        annotated_frame = VERTEX_LABEL_ANNOTATOR.annotate(annotated_frame, keypoints, CONFIG.labels)
        yield annotated_frame


def run_player_detection(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = load_model(PLAYER_DETECTION_MODEL_PATH, device)
    for frame in sv.get_video_frames_generator(source_path=source_video_path):
        result = player_detection_model(frame, imgsz=PLAYER_IMGSZ, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        annotated_frame = frame.copy()
        annotated_frame = BOX_ANNOTATOR.annotate(annotated_frame, detections)
        annotated_frame = BOX_LABEL_ANNOTATOR.annotate(annotated_frame, detections)
        yield annotated_frame


def run_ball_detection(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    ball_detection_model = load_model(BALL_DETECTION_MODEL_PATH, device)
    ball_tracker = BallTracker(buffer_size=20)
    ball_annotator = BallAnnotator(radius=6, buffer_size=10)

    def callback(image_slice: np.ndarray) -> sv.Detections:
        result = ball_detection_model(image_slice, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    slicer = sv.InferenceSlicer(
        callback=callback,
        overlap_filter_strategy=sv.OverlapFilter.NONE,
        slice_wh=(640, 640),
    )
    for frame in sv.get_video_frames_generator(source_path=source_video_path):
        detections = slicer(frame).with_nms(threshold=0.1)
        detections = ball_tracker.update(detections)
        annotated_frame = frame.copy()
        annotated_frame = ball_annotator.annotate(annotated_frame, detections)
        yield annotated_frame


def run_player_tracking(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = load_model(PLAYER_DETECTION_MODEL_PATH, device)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    for frame in sv.get_video_frames_generator(source_path=source_video_path):
        result = player_detection_model(frame, imgsz=PLAYER_IMGSZ, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)
        tids = detections.tracker_id if detections.tracker_id is not None else [None] * len(detections)
        labels = [str(t) if t is not None else "" for t in tids]
        annotated_frame = frame.copy()
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(annotated_frame, detections)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(annotated_frame, detections, labels=labels)
        yield annotated_frame


def run_team_classification(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = load_model(PLAYER_DETECTION_MODEL_PATH, device)

    crops = []
    for frame in tqdm(sv.get_video_frames_generator(source_path=source_video_path, stride=STRIDE),
                      desc='collecting crops'):
        result = player_detection_model(frame, imgsz=PLAYER_IMGSZ, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        crops += get_crops(frame, detections[detections.class_id == PLAYER_CLASS_ID])

    team_classifier = TeamClassifier(device=device)
    team_classifier.fit(crops)

    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    team_id_cache: dict = {}

    for frame in sv.get_video_frames_generator(source_path=source_video_path):
        result = player_detection_model(frame, imgsz=PLAYER_IMGSZ, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)

        players = detections[detections.class_id == PLAYER_CLASS_ID]
        if players.tracker_id is not None and len(players) > 0:
            new_mask = np.array([tid not in team_id_cache for tid in players.tracker_id])
            new_players = players[new_mask]
            if len(new_players) > 0:
                for tid, t in zip(new_players.tracker_id, team_classifier.predict(get_crops(frame, new_players))):
                    team_id_cache[tid] = int(t)
            players_team_id = np.array([team_id_cache.get(tid, 0) for tid in players.tracker_id])
        else:
            players_team_id = np.array([], dtype=int)

        goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
        goalkeepers_team_id = resolve_goalkeepers_team_id(players, players_team_id, goalkeepers)
        referees = detections[detections.class_id == REFEREE_CLASS_ID]

        all_players = sv.Detections.merge([players, goalkeepers, referees])
        color_lookup = np.concatenate([
            players_team_id,
            goalkeepers_team_id,
            np.full(len(referees), REFEREE_CLASS_ID, dtype=int),
        ])
        tids = all_players.tracker_id if all_players.tracker_id is not None else [None] * len(all_players)
        labels = [str(t) if t is not None else "" for t in tids]

        annotated_frame = frame.copy()
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(annotated_frame, all_players, custom_color_lookup=color_lookup)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(annotated_frame, all_players, labels, custom_color_lookup=color_lookup)
        yield annotated_frame


def run_radar(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    player_detection_model = load_model(PLAYER_DETECTION_MODEL_PATH, device)
    pitch_detection_model = load_model(PITCH_DETECTION_MODEL_PATH, device)

    # --- Phase 1: collect crops for team classifier ---
    crops = []
    for frame in tqdm(sv.get_video_frames_generator(source_path=source_video_path, stride=STRIDE),
                      desc='collecting crops'):
        frame = downscale(frame, PROCESS_WIDTH)
        result = player_detection_model(frame, imgsz=PLAYER_IMGSZ, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        crops += get_crops(frame, detections[detections.class_id == PLAYER_CLASS_ID])

    team_classifier = TeamClassifier(device=device)
    team_classifier.fit(crops)

    # --- Phase 2: main processing loop ---
    video_info = sv.VideoInfo.from_video_path(source_video_path)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    team_id_cache: dict = {}

    speed_estimator = SpeedAndDistanceEstimator(fps=float(video_info.fps or 25))

    view_transformer: Optional[ViewTransformer] = None
    keypoints: Optional[sv.KeyPoints] = None
    camera_estimator: Optional[CameraMovementEstimator] = None
    accumulated_dx, accumulated_dy = 0.0, 0.0
    frame_count = 0

    for frame in sv.get_video_frames_generator(source_path=source_video_path):

        # Downscale 4K → 1080p before all processing (cuts memory & inference time)
        frame = downscale(frame, PROCESS_WIDTH)

        # Camera movement estimation
        if camera_estimator is None:
            camera_estimator = CameraMovementEstimator(frame)
        dx, dy = camera_estimator.update(frame)
        accumulated_dx += dx
        accumulated_dy += dy

        # Pitch detection (strided) → rebuild homography transformer
        if frame_count % PITCH_DETECTION_STRIDE == 0:
            result = pitch_detection_model(frame, verbose=False)[0]
            keypoints = sv.KeyPoints.from_ultralytics(result)
            new_transformer = _build_transformer(keypoints)
            if new_transformer is not None:
                if view_transformer is not None:
                    # Blend new homography with previous to suppress frame-to-frame jitter
                    new_transformer.m = (
                        HOMOGRAPHY_ALPHA * new_transformer.m
                        + (1.0 - HOMOGRAPHY_ALPHA) * view_transformer.m
                    )
                view_transformer = new_transformer
            accumulated_dx, accumulated_dy = 0.0, 0.0  # reset on fresh homography

        # Player + ball detection
        result = player_detection_model(frame, imgsz=PLAYER_IMGSZ, verbose=False)[0]
        raw_detections = sv.Detections.from_ultralytics(result)

        # Extract ball BEFORE ByteTrack — tracker requires 3 consecutive frames
        # which filters sporadic ball detections. Apply confidence threshold to
        # suppress false positives (white pitch markings, advertising boards).
        ball_raw = raw_detections[
            (raw_detections.class_id == BALL_CLASS_ID) &
            (raw_detections.confidence >= BALL_MIN_CONF)
        ]
        if len(ball_raw) > 1:
            best = int(np.argmax(ball_raw.confidence))
            ball = ball_raw[[best]]
        else:
            ball = ball_raw

        detections = tracker.update_with_detections(raw_detections)
        players = detections[detections.class_id == PLAYER_CLASS_ID]
        goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
        referees = detections[detections.class_id == REFEREE_CLASS_ID]

        # Team classification (cached by tracker_id)
        if players.tracker_id is not None and len(players) > 0:
            new_mask = np.array([tid not in team_id_cache for tid in players.tracker_id])
            new_players = players[new_mask]
            if len(new_players) > 0:
                for tid, t in zip(new_players.tracker_id, team_classifier.predict(get_crops(frame, new_players))):
                    team_id_cache[tid] = int(t)
            players_team_id = np.array([team_id_cache.get(tid, 0) for tid in players.tracker_id])
        else:
            players_team_id = np.array([], dtype=int)

        goalkeepers_team_id = resolve_goalkeepers_team_id(players, players_team_id, goalkeepers)
        referees_color = np.full(len(referees), REFEREE_CLASS_ID, dtype=int)

        all_players = sv.Detections.merge([players, goalkeepers, referees])
        color_lookup = np.concatenate([players_team_id, goalkeepers_team_id, referees_color])

        # Speed & distance: camera-corrected foot positions → world coords (cm)
        ball_world_xy: Optional[np.ndarray] = None
        if view_transformer is not None and len(all_players) > 0:
            foot_px = all_players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            foot_px_corrected = foot_px - np.array([accumulated_dx, accumulated_dy])
            try:
                world_xy = view_transformer.transform_points(foot_px_corrected.astype(np.float32))
                if all_players.tracker_id is not None:
                    speed_estimator.update(all_players.tracker_id, world_xy)
            except Exception:
                pass

            if len(ball) > 0:
                ball_px = ball.get_anchors_coordinates(sv.Position.CENTER)[0:1]
                ball_px_corrected = ball_px - np.array([accumulated_dx, accumulated_dy])
                try:
                    ball_world_xy = view_transformer.transform_points(ball_px_corrected.astype(np.float32))[0]
                except Exception:
                    pass

        # Labels: tracker ID + current speed
        tids = all_players.tracker_id if all_players.tracker_id is not None else [None] * len(all_players)
        labels = []
        for tid in tids:
            if tid is None:
                labels.append("")
            else:
                spd = speed_estimator.get_speed(int(tid))
                labels.append(f"#{int(tid)} {spd:.0f}km/h" if spd > 0.5 else f"#{int(tid)}")

        # --- Annotate frame ---
        annotated_frame = frame.copy()

        # Player ellipses + speed labels
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(annotated_frame, all_players, custom_color_lookup=color_lookup)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(annotated_frame, all_players, labels, custom_color_lookup=color_lookup)

        # Cumulative distance below each player
        annotated_frame = draw_distance_labels(annotated_frame, all_players, speed_estimator)

        # Ball marker
        if len(ball) > 0:
            annotated_frame = TRIANGLE_ANNOTATOR.annotate(annotated_frame, ball)

        # Radar (bottom centre)
        if view_transformer is not None:
            h, w, _ = frame.shape
            radar = render_radar(all_players, view_transformer, color_lookup, ball_world_xy=ball_world_xy)
            radar = sv.resize_image(radar, (w // 2, h // 2))
            radar_h, radar_w = radar.shape[:2]
            rect = sv.Rect(
                x=w // 2 - radar_w // 2,
                y=h - radar_h,
                width=radar_w,
                height=radar_h,
            )
            annotated_frame = sv.draw_image(annotated_frame, radar, opacity=0.5, rect=rect)

        frame_count += 1
        yield annotated_frame


def main(source_video_path: str, target_video_path: str, device: str, mode: Mode) -> None:
    runners = {
        Mode.PITCH_DETECTION: run_pitch_detection,
        Mode.PLAYER_DETECTION: run_player_detection,
        Mode.BALL_DETECTION: run_ball_detection,
        Mode.PLAYER_TRACKING: run_player_tracking,
        Mode.TEAM_CLASSIFICATION: run_team_classification,
        Mode.RADAR: run_radar,
    }
    if mode not in runners:
        raise NotImplementedError(f"Mode {mode} is not implemented.")

    frame_generator = runners[mode](source_video_path=source_video_path, device=device)
    video_info = sv.VideoInfo.from_video_path(source_video_path)

    with sv.VideoSink(target_video_path, video_info) as sink:
        for frame in frame_generator:
            sink.write_frame(frame)
            preview = downscale(frame, DISPLAY_WIDTH)
            cv2.imshow("Football AI", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_video_path', type=str, required=True)
    parser.add_argument('--target_video_path', type=str, required=True)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--mode', type=Mode, default=Mode.PLAYER_DETECTION)
    args = parser.parse_args()
    main(
        source_video_path=args.source_video_path,
        target_video_path=args.target_video_path,
        device=args.device,
        mode=args.mode,
    )
