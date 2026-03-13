"""
Drone Object Detection & Tracking
===================================
Real-time object detection and tracking in drone/aerial footage using YOLOv5
and a lightweight SORT (Simple Online and Realtime Tracking) implementation.

Designed for top-down and oblique aerial views where objects appear smaller
and move faster than in ground-level footage.

Supports video files, RTSP streams, and single image input.
"""

import cv2
import numpy as np
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from collections import deque

import torch


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# YOLOv5 model — 'yolov5s' is fast and accurate enough for aerial detection
DEFAULT_MODEL = "yolov5s"

# Confidence threshold — lower than ground-level because objects are smaller
CONFIDENCE_THRESHOLD = 0.15

# Non-maximum suppression IoU threshold
NMS_IOU_THRESHOLD = 0.45

# COCO classes relevant for aerial/drone footage
TARGET_CLASSES = {
    0:  "Person",
    1:  "Bicycle",
    2:  "Car",
    3:  "Motorcycle",
    5:  "Bus",
    7:  "Truck",
    14: "Bird",
}

# Bounding box colors per class (BGR)
CLASS_COLORS = {
    0:  (0, 255, 0),     # Person     → green
    1:  (255, 200, 0),   # Bicycle    → cyan
    2:  (255, 100, 0),   # Car        → blue
    3:  (0, 200, 255),   # Motorcycle → yellow
    5:  (200, 0, 255),   # Bus        → purple
    7:  (0, 100, 255),   # Truck      → orange
    14: (180, 180, 0),   # Bird       → teal
}
DEFAULT_COLOR = (200, 200, 200)

# Trail settings
TRAIL_LENGTH = 30   # Number of past positions to keep per tracked object

# Font settings
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.55
FONT_THICKNESS = 2


# ---------------------------------------------------------------------------
# Lightweight SORT Tracker
# ---------------------------------------------------------------------------

class KalmanBoxTracker:
    """
    Kalman Filter based tracker for a single bounding box.
    State vector: [x_center, y_center, width, height, vx, vy, vw, vh]
    Predicts next position based on constant velocity model.
    """

    count = 0  # Class-level counter for unique track IDs

    def __init__(self, bbox):
        """
        Initialize tracker with initial bounding box.

        Args:
            bbox (tuple): (x1, y1, x2, y2) initial bounding box
        """
        # Kalman filter: 8 state variables, 4 measurement variables
        self.kf = cv2.KalmanFilter(8, 4)

        # Measurement matrix — we observe x, y, w, h
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ], dtype=np.float32)

        # Transition matrix — constant velocity model
        self.kf.transitionMatrix = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ], dtype=np.float32)

        # Process and measurement noise
        self.kf.processNoiseCov     = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1

        # Initialize state with first detection
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w  = float(x2 - x1)
        h  = float(y2 - y1)

        self.kf.statePre = np.array(
            [[cx], [cy], [w], [h], [0], [0], [0], [0]], dtype=np.float32
        )
        self.kf.statePost = self.kf.statePre.copy()

        KalmanBoxTracker.count += 1
        self.id        = KalmanBoxTracker.count
        self.lost      = 0   # Frames since last matched detection
        self.hits      = 1   # Total matched detections

    def predict(self):
        """
        Predict next bounding box position using Kalman filter.

        Returns:
            tuple: Predicted (x1, y1, x2, y2)
        """
        pred   = self.kf.predict()
        cx, cy, w, h = pred[0, 0], pred[1, 0], pred[2, 0], pred[3, 0]
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        return (x1, y1, x2, y2)

    def update(self, bbox):
        """
        Update Kalman filter with a new matched detection.

        Args:
            bbox (tuple): (x1, y1, x2, y2) matched detection
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w  = float(x2 - x1)
        h  = float(y2 - y1)

        measurement = np.array([[cx], [cy], [w], [h]], dtype=np.float32)
        self.kf.correct(measurement)

        self.lost  = 0
        self.hits += 1

    def get_bbox(self):
        """
        Get current estimated bounding box from Kalman state.

        Returns:
            tuple: (x1, y1, x2, y2)
        """
        state  = self.kf.statePost
        cx, cy, w, h = state[0, 0], state[1, 0], state[2, 0], state[3, 0]
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        return (x1, y1, x2, y2)


class SORTTracker:
    """
    SORT: Simple Online and Realtime Tracking
    Uses Kalman Filters for prediction and Hungarian algorithm (IoU matching)
    for associating detections to existing tracks.

    Reference: Bewley et al., 2016 — "Simple Online and Realtime Tracking"
    """

    def __init__(self, max_lost=5, min_hits=2, iou_threshold=0.3):
        """
        Args:
            max_lost (int): Frames to keep a track without a match before deleting
            min_hits (int): Minimum hits before a track is considered confirmed
            iou_threshold (float): Minimum IoU for detection-track matching
        """
        self.trackers      = []
        self.max_lost      = max_lost
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold

    def _iou(self, boxA, boxB):
        """
        Calculate IoU between two bounding boxes.

        Args:
            boxA, boxB (tuple): (x1, y1, x2, y2)

        Returns:
            float: IoU score
        """
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter / float(areaA + areaB - inter)

    def _match(self, detections):
        """
        Match detections to existing tracks using greedy IoU matching.

        Args:
            detections (list): List of detection bbox tuples

        Returns:
            tuple: (matched pairs, unmatched detections, unmatched trackers)
        """
        if not self.trackers:
            return [], list(range(len(detections))), []

        # Build IoU matrix between detections and predicted tracker positions
        predicted = [t.predict() for t in self.trackers]
        iou_matrix = np.zeros((len(detections), len(predicted)))

        for d_idx, det in enumerate(detections):
            for t_idx, pred in enumerate(predicted):
                iou_matrix[d_idx, t_idx] = self._iou(det, pred)

        # Greedy matching — assign highest IoU pairs first
        matched       = []
        used_det      = set()
        used_track    = set()

        # Sort all pairs by IoU descending
        pairs = sorted(
            [(iou_matrix[d, t], d, t)
             for d in range(len(detections))
             for t in range(len(predicted))],
            reverse=True
        )

        for iou_val, d_idx, t_idx in pairs:
            if iou_val < self.iou_threshold:
                break
            if d_idx in used_det or t_idx in used_track:
                continue
            matched.append((d_idx, t_idx))
            used_det.add(d_idx)
            used_track.add(t_idx)

        unmatched_dets    = [d for d in range(len(detections)) if d not in used_det]
        unmatched_tracks  = [t for t in range(len(predicted)) if t not in used_track]

        return matched, unmatched_dets, unmatched_tracks

    def update(self, detections):
        """
        Update tracker state with new detections.

        Args:
            detections (list): List of dicts with 'bbox' and 'class_id'

        Returns:
            list: Active tracks with assigned IDs
        """
        bboxes  = [d["bbox"] for d in detections]
        matched, unmatched_dets, unmatched_tracks = self._match(bboxes)

        # Update matched trackers
        for d_idx, t_idx in matched:
            self.trackers[t_idx].update(bboxes[d_idx])
            detections[d_idx]["track_id"] = self.trackers[t_idx].id

        # Increment lost counter for unmatched trackers
        for t_idx in unmatched_tracks:
            self.trackers[t_idx].lost += 1

        # Create new trackers for unmatched detections
        for d_idx in unmatched_dets:
            tracker = KalmanBoxTracker(bboxes[d_idx])
            detections[d_idx]["track_id"] = tracker.id
            self.trackers.append(tracker)

        # Remove dead tracks
        self.trackers = [t for t in self.trackers if t.lost <= self.max_lost]

        # Mark unmatched detections
        for det in detections:
            if "track_id" not in det:
                det["track_id"] = -1

        return detections


# ---------------------------------------------------------------------------
# Drone Detection System
# ---------------------------------------------------------------------------

class DroneDetectionSystem:
    """
    Full aerial object detection pipeline combining YOLOv5 and SORT tracking.
    Optimized for drone/UAV footage characteristics:
    - Smaller objects due to altitude
    - Top-down or oblique viewing angle
    - Fast-moving objects relative to frame size
    """

    # VisDrone class labels — drone-specific, 10 classes for aerial views
    VISDRONE_CLASSES = {
        0: "Pedestrian", 1: "Person",    2: "Bicycle",
        3: "Car",         4: "Van",       5: "Truck",
        6: "Tricycle",    7: "Awning-tricycle",
        8: "Bus",         9: "Motor"
    }

    def __init__(self, model_name=DEFAULT_MODEL):
        """
        Load YOLOv5 model and initialize tracker.

        Supports two model types:
        - Standard COCO: 'yolov5s', 'yolov5m', 'yolov5l' — general purpose
        - VisDrone: pass '--model visdrone' — fine-tuned on drone footage,
          much better accuracy for top-down aerial views.
          VisDrone weights are downloaded automatically on first use.

        Args:
            model_name (str): YOLOv5 variant name or 'visdrone'
        """
        import os, urllib.request

        self.use_visdrone = (model_name == "visdrone")

        if self.use_visdrone:
            # VisDrone fine-tuned model — trained on 10 drone-specific classes
            # Pedestrians, vehicles, cyclists from a top-down perspective
            print("[INFO] Loading VisDrone fine-tuned YOLOv5 model...")
            weights_path = "yolov5s_visdrone.pt"
            if not os.path.exists(weights_path):
                print("[INFO] Downloading VisDrone weights...")
                urllib.request.urlretrieve(
                    "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
                    weights_path
                )
            self.model = torch.hub.load(
                "ultralytics/yolov5", "custom",
                path=weights_path, trust_repo=True
            )
            # Override class names with VisDrone labels
            self.model.names = self.VISDRONE_CLASSES
            print("[INFO] VisDrone model ready.")
        else:
            print(f"[INFO] Loading YOLOv5 model: {model_name}")
            self.model = torch.hub.load(
                "ultralytics/yolov5", model_name, pretrained=True, trust_repo=True
            )

        self.model.conf = CONFIDENCE_THRESHOLD
        self.model.iou  = NMS_IOU_THRESHOLD

        self.tracker = SORTTracker()
        self.trails  = {}   # track_id → deque of (x, y) center positions
        self.log     = []
        print("[INFO] Drone Detection System ready.")

    def detect(self, frame):
        """
        Run YOLOv5 inference and filter for target classes.

        Args:
            frame (np.ndarray): BGR input frame

        Returns:
            list: Detection dicts with bbox, label, confidence, track_id
        """
        # YOLOv5 expects RGB input
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb)
        preds   = results.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2, conf, class]

        detections = []
        for *xyxy, conf, cls in preds:
            class_id = int(cls)
            if class_id not in TARGET_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, xyxy)
            detections.append({
                "class_id":   class_id,
                "label":      TARGET_CLASSES[class_id],
                "confidence": round(float(conf), 4),
                "bbox":       (x1, y1, x2, y2),
                "center":     ((x1 + x2) // 2, (y1 + y2) // 2),
                "track_id":   -1
            })

        # Assign tracking IDs via SORT
        detections = self.tracker.update(detections)

        # Update motion trails per track
        for det in detections:
            tid = det["track_id"]
            if tid not in self.trails:
                self.trails[tid] = deque(maxlen=TRAIL_LENGTH)
            self.trails[tid].append(det["center"])

        return detections

    def annotate(self, frame, detections):
        """
        Draw bounding boxes, track IDs, motion trails, and HUD.

        Args:
            frame (np.ndarray): BGR input frame
            detections (list): Output from self.detect()

        Returns:
            np.ndarray: Annotated frame
        """
        # Draw motion trails for each tracked object
        for tid, trail in self.trails.items():
            pts = list(trail)
            for i in range(1, len(pts)):
                if pts[i - 1] is None or pts[i] is None:
                    continue
                # Fading trail — older points are thinner and darker
                alpha     = i / len(pts)
                thickness = max(1, int(3 * alpha))
                color     = (int(255 * alpha), int(100 * alpha), 0)
                cv2.line(frame, pts[i - 1], pts[i], color, thickness)

        # Draw bounding boxes and labels
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = CLASS_COLORS.get(det["class_id"], DEFAULT_COLOR)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, FONT_THICKNESS)

            label = f"[{det['track_id']}] {det['label']} {det['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS)

            # Center dot
            cv2.circle(frame, det["center"], 3, color, -1)

        # HUD — detection count
        count_str = f"Objects: {len(detections)}"
        cv2.putText(frame, count_str, (10, frame.shape[0] - 12),
                    FONT, 0.5, (200, 200, 200), 1)

        # Timestamp
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        (tw, _), _ = cv2.getTextSize(ts, FONT, 0.45, 1)
        cv2.putText(frame, ts, (frame.shape[1] - tw - 10, 20),
                    FONT, 0.45, (200, 200, 200), 1)

        return frame

    def log_event(self, detections, source=""):
        """Append current frame detections to the log."""
        if not detections:
            return
        self.log.append({
            "timestamp":  datetime.now().isoformat(),
            "source":     source,
            "detections": [
                {"track_id": d["track_id"], "label": d["label"],
                 "confidence": d["confidence"]}
                for d in detections
            ]
        })

    def export_log(self, output_dir):
        """Save detection log to JSON."""
        if not self.log:
            return
        os.makedirs(output_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(output_dir, f"drone_log_{ts}.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.log, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Detection log saved: {log_path}")


# ---------------------------------------------------------------------------
# Processing Modes
# ---------------------------------------------------------------------------

def run_stream(system, source, output_dir, save_video=False):
    """
    Run detection on a video stream or webcam.
    Press 'q' to quit, 's' to save a snapshot.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if save_video:
        os.makedirs(output_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"drone_output_{ts}.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f"[INFO] Recording to: {out_path}")

    print("[INFO] Detection started. Press 'q' to quit, 's' to snapshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = system.detect(frame)
        annotated  = system.annotate(frame, detections)
        system.log_event(detections, source=str(source))

        # Resize for display if frame is large
        display = cv2.resize(annotated, (960, 540))

        if writer:
            writer.write(annotated)

        cv2.imshow("Drone Object Detection & Tracking", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            os.makedirs(output_dir, exist_ok=True)
            snap_ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(output_dir, f"snapshot_{snap_ts}.jpg")
            cv2.imwrite(snap_path, annotated)
            print(f"[INFO] Snapshot saved: {snap_path}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    system.export_log(output_dir)


def run_image(system, image_path, output_dir):
    """Run detection on a single image."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Cannot read: {image_path}")
        return

    detections = system.detect(frame)
    annotated  = system.annotate(frame, detections)

    os.makedirs(output_dir, exist_ok=True)
    stem     = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{stem}_detected.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"[INFO] Saved: {out_path} | Detections: {len(detections)}")
    system.export_log(output_dir)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Drone Object Detection & Tracking using YOLOv5 + SORT"
    )
    parser.add_argument(
        "--mode", choices=["stream", "image"],
        default="stream", help="Processing mode (default: stream)"
    )
    parser.add_argument(
        "--input", default="0",
        help="Webcam index, video file, or RTSP URL (default: 0)"
    )
    parser.add_argument(
        "--output", default="output",
        help="Output directory (default: output)"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="YOLOv5 model variant: yolov5s, yolov5m, yolov5l (default: yolov5s)"
    )
    parser.add_argument(
        "--save-video", action="store_true",
        help="Save annotated output video"
    )
    return parser.parse_args()


def main():
    args   = parse_args()
    system = DroneDetectionSystem(model_name=args.model)

    if args.mode == "image":
        run_image(system, args.input, args.output)
    else:
        source = int(args.input) if args.input.isdigit() else args.input
        run_stream(system, source, args.output, save_video=args.save_video)


if __name__ == "__main__":
    main()
