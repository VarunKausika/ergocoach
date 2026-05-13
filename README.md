# ErgoVision

Real-time desk ergonomics coach built in Python. Uses your webcam and a local YOLO-Pose model to continuously analyse your posture, score it 0–100, and surface insights like *"your posture drops 12 pts/hr after 90 minutes"* or *"you improve 18 pts after breaks longer than 5 minutes"*.

All inference runs **locally** — no frames ever leave your machine after the one-time model download.

---

## How it works

```
Webcam → YOLO-Pose (local) → 17 keypoints
                                   │
              ┌────────────────────┼──────────────────────┐
              ▼                    ▼                       ▼
        Geometry engine      Composite scorer       Temporal engine
        (6 ergonomic         (weighted 0–100)       (fatigue slope,
         metrics)                                    worst hour,
                                                     break recovery)
              │                    │                       │
              ▼                    ▼                       ▼
        OpenCV window         SQLite (local)        Dash dashboard
        (live skeleton         persistence          (browser tab)
         + score HUD)
```

On first run ErgoVision asks you to sit up straight for 5 seconds — this calibrates personal baselines for screen distance and shoulder hunch so the scores reflect *your* posture, not an average.

---

## Metrics

| Metric | Healthy range | What it catches |
|---|---|---|
| Neck forward angle | < 20° | "Tech neck" / forward head posture |
| Shoulder symmetry | < 0.10 ratio | Leaning to one side |
| Head tilt | < 10° | Tilting head for phone or uneven monitor |
| Screen distance | ≈ calibrated baseline | Leaning too close to the screen |
| Shoulder hunch | ≈ calibrated baseline | Raised / hunched shoulders |
| Wrist position | Wrists at or below elbows | Keyboard or desk too high |

The composite score weights these: neck 30 %, hunch 20 %, symmetry 15 %, screen distance 15 %, tilt 10 %, wrist 10 %. All weights are configurable in `config.yaml`.

---

## Requirements

- Python 3.10+
- A standard USB or built-in webcam
- A free [Roboflow account](https://roboflow.com) — API key needed **only for the first model download** (~25 MB). After that the app runs fully offline.

---

## Installation

```powershell
# Clone the repo
git clone <your-repo-url>
cd ergocoach

# Create a virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -e .
```

Or with [uv](https://github.com/astral-sh/uv):

```powershell
uv sync
```

---

## First run

```powershell
# Set your Roboflow API key (needed once for model download)
$env:ROBOFLOW_API_KEY = "your_key_here"   # PowerShell
# export ROBOFLOW_API_KEY="your_key_here" # bash

python main.py
```

What happens:

1. The YOLOv8-Pose model downloads (~25 MB) and is cached locally.
2. A calibration window opens — sit up straight and look at the camera for 5 seconds.
3. The live overlay window opens with your skeleton and score HUD.
4. A Dash dashboard opens at `http://127.0.0.1:8050`.

Subsequent runs skip steps 1–2 and launch directly.

---

## Running

```powershell
python main.py [options]
```

| Option | Description |
|---|---|
| `--config PATH` | Path to config file (default: `config.yaml`) |
| `--webcam N` | Webcam device ID override (default: 0) |
| `--no-dashboard` | Skip launching the Dash browser tab |
| `--recalibrate` | Force a fresh calibration on startup |

**Controls in the OpenCV window:**

| Key | Action |
|---|---|
| `Q` | Quit and save session summary |
| `P` | Pause monitoring |
| `R` | Resume monitoring |

---

## Live overlay

```
┌─────────────────────────────────────────────┐
│  ◉ ← nose                                   │
│ / \                                         │
│◉   ◉ ← eyes                                │
│|   |                                        │
│◉   ◉ ← ears                                │
│ \ /                                         │
│  ◉───◉ ← shoulders                         │
│  |   |                                      │
│  ◉   ◉ ← elbows                            │
│  |   |                                      │
│  ◉   ◉ ← wrists                            │
├─────────────────────────────────────────────┤
│ SCORE  78 / 100   [FAIR]  ████████████░░    │
│ Neck:16.2°+  Sym:0.08+  Tilt:4.1°+  Wrist:12px+ │
│ Session: 2m 14s   |   Last break: 47m ago   │
│                              [P] Pause [Q] Quit │
└─────────────────────────────────────────────┘
```

Score colour coding: green ≥ 75, yellow 50–74, red < 50.

---

## Dashboard

Open `http://127.0.0.1:8050` in any browser. It refreshes every 5 seconds.

- **Session timeline** — live line chart of composite score with break periods shaded
- **Stat cards** — avg score, % time in good / fair / poor posture, breaks taken
- **7-day trend** — bar chart of daily average scores from previous sessions

---

## Desktop notifications

ErgoVision fires a native OS notification (via `plyer`) when:

- Your average score drops below 50 for a sustained period, with a specific message based on which metric is worst (neck, shoulder lean, or general)
- You've been sitting continuously past the `break_reminder_min` threshold (default 90 min)
- You've maintained a score above 80 for 30+ consecutive minutes (positive reinforcement)

Minimum interval between nudges is configurable (`min_nudge_interval_sec`, default 5 min).

---

## Configuration

Edit `config.yaml` to customise behaviour:

```yaml
webcam_id: 0                    # device index
model_id: yolov8x-pose-640      # or yolov8n-pose-640 for faster/weaker
inference_interval_sec: 1.0     # seconds between inference calls

scoring:
  weights:
    neck: 0.30
    symmetry: 0.15
    tilt: 0.10
    distance: 0.15
    hunch: 0.20
    wrist: 0.10

notifications:
  min_nudge_interval_sec: 300   # minimum gap between nudges
  poor_posture_threshold: 50    # score below which "poor" nudge fires
  break_reminder_min: 90        # sitting minutes before break reminder

dashboard:
  port: 8050

database:
  path: data/ergovision.db
```

---

## Project structure

```
ergocoach/
├── main.py                        # entry point
├── config.yaml                    # user settings
├── pyproject.toml
├── ergovision/
│   ├── config.py                  # YAML loader with defaults
│   ├── inference_engine.py        # Roboflow model wrapper → (17,3) keypoints
│   ├── keypoint_geometry.py       # 6 ergonomic metrics (pure NumPy geometry)
│   ├── scoring.py                 # piecewise sub-scores → weighted composite
│   ├── calibration.py             # first-run baseline capture
│   ├── capture.py                 # main OpenCV loop
│   ├── overlay.py                 # skeleton + HUD drawing
│   ├── database.py                # SQLite — sessions, samples, breaks, calibration
│   ├── breaks.py                  # absence detection → break records
│   ├── patterns.py                # fatigue slope, worst hour, break recovery
│   ├── nudges.py                  # context-aware notification logic
│   └── dashboard.py               # Dash app (background thread)
├── tests/
│   ├── test_geometry.py           # unit tests for angle/distance calculations
│   └── test_scoring.py            # unit tests for score mapping
└── data/
    └── ergovision.db              # SQLite database (auto-created)
```

---

## Running tests

```powershell
pytest
# or with coverage
pytest --cov=ergovision
```

---

## Performance notes

| Machine | Recommended model | Inference interval |
|---|---|---|
| Modern laptop with GPU | `yolov8x-pose-640` | 1 s |
| CPU-only / older machine | `yolov8n-pose-640` | 2–3 s |

Ergonomic coaching doesn't need per-frame inference — posture changes slowly. At 1 inference/second the app uses well under 100 MB/day in SQLite storage.

---

## Privacy

- **No images stored** — only numeric metrics (angles, scores) are written to SQLite.
- **No cloud sync** — the database is a local file; nothing leaves your machine after the initial model download.
- **Camera stays local** — frames exist only in memory during the processing loop.
- **Roboflow API key** is used once to authenticate the model weight download. It is never sent with inference calls.

---

## Troubleshooting

**Webcam won't open**
Try `--webcam 1` (or 2) if device 0 is in use by another app.

**Low keypoint confidence / noisy scores**
Improve lighting — face the light source, avoid strong backlighting. The model requires a clear view of your upper body.

**Score seems wrong even with good posture**
Run `python main.py --recalibrate` to reset your personal baselines.

**Dash dashboard doesn't open**
Check that port 8050 is free, or change `dashboard.port` in `config.yaml`. Use `--no-dashboard` to disable it entirely.

**Slow inference on CPU**
Switch to the nano model in `config.yaml`:
```yaml
model_id: yolov8n-pose-640
inference_interval_sec: 2.0
```