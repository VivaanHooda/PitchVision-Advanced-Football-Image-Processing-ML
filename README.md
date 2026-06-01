# Football AI ⚽

A computer vision pipeline for real-time football video analysis. Detects and tracks players, classifies teams, estimates player speed and distance, and projects all positions onto a live bird's-eye radar — running fully locally with no external API dependencies.

## Features

### Detection & Tracking
- **Player detection** — detects players, goalkeepers, referees, and the ball using a custom-trained YOLOv8 model
- **Ball detection** — dedicated sliced-inference ball detector with motion trail
- **Persistent player tracking** — ByteTrack assigns stable IDs across frames, handling occlusions and re-entries
- **Pitch keypoint detection** — localises 32 structural pitch landmarks (corners, penalty spots, centre circle, etc.)

### Team Classification
- **Automatic team assignment** — KMeans clustering on HSV jersey-colour histograms separates two teams with no manual labelling
- **Goalkeeper assignment** — goalkeepers are assigned to the nearest team centroid
- **ID-cached classification** — once a player's tracker ID is assigned a team, it is never re-classified, keeping colour labels stable throughout the clip

### Speed & Distance
- **Per-player speed (km/h)** — computed from camera-corrected, perspective-transformed world positions; capped at 38 km/h (realistic football top speed)
- **Cumulative distance (m)** — total metres run per player, displayed below each ellipse
- **Camera movement compensation** — Lucas-Kanade optical flow removes camera pan/tilt from position deltas before speed is calculated

### Radar (Bird's-Eye View)
- **Live pitch overlay** — a to-scale top-down pitch diagram rendered at the bottom of the frame
- **Homographic projection** — detected pitch keypoints build a perspective transform mapping video pixels to real-world pitch coordinates (cm)
- **RANSAC homography** — outlier keypoints are rejected; only well-localised landmarks contribute to the transform
- **Homography smoothing** — consecutive homography matrices are blended to eliminate frame-to-frame jitter
- **Ball position** — ball projected onto the radar as a yellow dot
- **Team-coloured dots** — each player shown in their team colour; referees shown separately

### Performance
- **fp16 inference on Apple Silicon (MPS)** — all YOLO models run in half precision
- **4K → 1080p downscale** — frames are resized to 1920px before any processing
- **Strided pitch detection** — pitch keypoints are recomputed every 4 frames, reusing the smoothed homography in between
- **1280px preview window** — `cv2.imshow` renders a lightweight preview independent of the saved output resolution

---

## Installation

Requires Python >= 3.8.

```bash
# Clone and install the package
git clone https://github.com/roboflow/sports.git
cd sports
pip install -e .

# Install example dependencies
cd examples/soccer
pip install -r requirements.txt

# Download models and sample videos (~500 MB)
bash setup.sh
```

---

## Usage

```bash
cd examples/soccer

python main.py \
  --source_video_path data/0bfacc_0.mp4 \
  --target_video_path output.mp4 \
  --device mps \
  --mode RADAR
```

**`--device`** options: `mps` (Apple Silicon), `cuda:0` (NVIDIA GPU), `cpu`

### Modes

| Mode | Description |
|---|---|
| `PITCH_DETECTION` | Detects and labels all 32 pitch keypoints |
| `PLAYER_DETECTION` | Bounding boxes around all detected entities |
| `BALL_DETECTION` | Ball position with coloured motion trail |
| `PLAYER_TRACKING` | Persistent player IDs via ByteTrack |
| `TEAM_CLASSIFICATION` | Players coloured by team; goalkeepers auto-assigned |
| `RADAR` | Full pipeline — team colours, speed/distance labels, ball marker, live bird's-eye radar |

---

## Radar Mode — What You See

```
┌─────────────────────────────────────────────┐
│  #11 27km/h    #5 31km/h    #9 18km/h       │  ← player ID + speed
│     14m            8m           22m          │  ← cumulative distance
│                                              │
│        [ellipses coloured by team]           │
│                  ▲                           │  ← triangle = ball
│                                              │
│  ┌──────────── radar ────────────────────┐   │
│  │  ●  ● ●       ○  ○   ○     ●  ●      │   │  ← pink = team A
│  │      ○ ○   ●        ○  ○           │   │  ← blue = team B
│  │            ◎                          │   │  ← yellow = ball
│  └────────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
```

---

## Project Structure

```
sports/
├── examples/soccer/
│   ├── main.py                        # entry point & all mode runners
│   └── data/                          # models + videos (downloaded by setup.sh)
└── sports/
    ├── annotators/soccer.py           # pitch drawing, point overlay
    ├── common/
    │   ├── ball.py                    # BallTracker, BallAnnotator
    │   ├── camera_movement.py         # Lucas-Kanade optical flow camera estimator
    │   ├── speed_distance.py          # per-player speed (km/h) + distance (m)
    │   ├── team.py                    # HSV colour histogram team classifier
    │   └── view.py                    # perspective ViewTransformer (RANSAC)
    └── configs/soccer.py              # SoccerPitchConfiguration (32 keypoints, cm units)
```

---

## Models

| Model | Purpose | Architecture |
|---|---|---|
| `football-player-detection.pt` | Detects players, goalkeepers, referees, ball | YOLOv8 |
| `football-pitch-detection.pt` | Localises 32 pitch keypoints | YOLOv8-pose |
| `football-ball-detection.pt` | Dedicated high-recall ball detector (sliced inference) | YOLOv8 |

All models are downloaded automatically by `setup.sh` from Google Drive.

---

## Datasets

| Use case | Dataset |
|---|---|
| Soccer player detection | [![Download](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) |
| Soccer ball detection | [![Download](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg) |
| Soccer pitch keypoint detection | [![Download](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi) |
| Basketball court keypoint detection | [![Download](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2) |
| Basketball jersey numbers OCR | [![Download](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/roboflow-jvuqo/basketball-jersey-numbers-ocr) |

---

## License

- **YOLOv8 / Ultralytics** — [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
- **Supervision** — [MIT](https://github.com/roboflow/supervision/blob/develop/LICENSE.md)
- **This repository** — MIT
