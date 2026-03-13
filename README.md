# Drone Object Detection & Tracking

Real-time object detection and tracking in **drone/aerial footage** using **YOLOv5** and a custom **SORT** (Simple Online and Realtime Tracking) implementation with **Kalman Filters**.

Optimized for aerial viewing conditions: smaller objects, top-down perspective, and fast movement relative to frame size.

---

## Features

- Object detection using YOLOv5 (pretrained on COCO)
- Multi-object tracking with SORT — persistent track IDs across frames
- Kalman Filter prediction for smooth tracking through occlusions
- Motion trail visualization per tracked object (fading effect)
- Optimized confidence thresholds for aerial/small object detection
- JSON detection log export per session
- Optional annotated video recording
- Snapshot capture during live monitoring (press `s`)

---

## Project Structure

```
drone-object-detection/
├── src/
│   └── detector.py        # YOLOv5 detection + SORT tracker + CLI
├── samples/               # Place drone footage or test images here
├── output/                # Annotated outputs and detection logs saved here
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/drone-object-detection.git
cd drone-object-detection
pip install -r requirements.txt
```

YOLOv5 weights are downloaded automatically from `torch.hub` on first run.

---

## Usage

### Video file
```bash
python src/detector.py --mode stream --input samples/drone_footage.mp4
```

### Save output video
```bash
python src/detector.py --mode stream --input samples/drone.mp4 --save-video
```

### Use a larger model for better accuracy
```bash
python src/detector.py --mode stream --input samples/drone.mp4 --model yolov5m
```

### Single image
```bash
python src/detector.py --mode image --input samples/aerial.jpg
```

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Save snapshot of current frame |

---

## How It Works

### Detection — YOLOv5
YOLOv5s is loaded from `torch.hub` with lower confidence threshold (0.30) than typical ground-level detection to account for small aerial objects.

### Tracking — SORT with Kalman Filter
Each detected object is assigned a Kalman Filter tracker that:
1. **Predicts** next position using a constant velocity motion model
2. **Matches** predictions to new detections via IoU-based greedy matching
3. **Updates** state with the matched detection
4. Keeps tracks alive for up to 5 frames without a match (handles occlusions)

### Motion Trails
Each track maintains a 30-frame position history drawn as a fading line — thicker and brighter for recent positions, thinner for older ones.

---

## Detection Log Output

```json
[
  {
    "timestamp": "2026-03-13T14:00:00",
    "source": "samples/drone.mp4",
    "detections": [
      { "track_id": 3, "label": "Car", "confidence": 0.812 },
      { "track_id": 5, "label": "Person", "confidence": 0.743 }
    ]
  }
]
```

---

## Supported Classes

| Class | Label |
|-------|-------|
| 0 | Person |
| 1 | Bicycle |
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |
| 14 | Bird |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| YOLOv5 (torch.hub) | Object detection |
| OpenCV | Video processing & annotation |
| NumPy | Array operations & Kalman matrix math |
| PyTorch | Model inference backend |

---

## License

MIT License — free to use and modify.
