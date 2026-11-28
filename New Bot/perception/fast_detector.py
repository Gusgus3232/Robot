
import os
import time
from pathlib import Path

import torch
import supervision as sv
from ultralytics import RTDETR


class FastPerception:

    def __init__(self, model_path=None):
        print("Initializing fast perception...")

        # Store model weights in a writable Windows user directory.
        if model_path is None:
            local_app_data = Path(
                os.environ.get(
                    "LOCALAPPDATA",
                    str(Path.home() / "AppData" / "Local")
                )
            )

            model_dir = local_app_data / "AutonomousRobot" / "models"
            model_dir.mkdir(parents=True, exist_ok=True)

            model_path = model_dir / "rtdetr-l.pt"

        else:
            model_path = Path(model_path).expanduser().resolve()
            model_path.parent.mkdir(parents=True, exist_ok=True)

        self.model_path = model_path

        print(f"Model location: {self.model_path}")

        # Use NVIDIA CUDA when available; otherwise CPU.
        self.device = 0 if torch.cuda.is_available() else "cpu"

        print(f"Fast perception device: {self.device}")
        print("Loading RT-DETR...")

        self.model = RTDETR(str(self.model_path))

        # Object tracking.
        self.tracker = sv.ByteTrack(
            frame_rate=30,
            lost_track_buffer=30
        )

        self.image_size = 416
        self.confidence = 0.20
        self.max_detections = 300

        print("RT-DETR ready.")
        print("ByteTrack ready.")

    def process(self, frame):

        start = time.perf_counter()

        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            max_det=self.max_detections,
            device=self.device,
            verbose=False
        )

        result = results[0]

        detections = sv.Detections.from_ultralytics(result)

        tracked = self.tracker.update_with_detections(
            detections
        )

        objects = []

        if tracked.class_id is not None:

            for i in range(len(tracked)):

                x1, y1, x2, y2 = tracked.xyxy[i]

                class_id = int(tracked.class_id[i])
                label = result.names[class_id]

                confidence = (
                    float(tracked.confidence[i])
                    if tracked.confidence is not None
                    else 0.0
                )

                track_id = (
                    int(tracked.tracker_id[i])
                    if tracked.tracker_id is not None
                    else -1
                )

                objects.append({
                    "id": track_id,
                    "label": label,
                    "confidence": confidence,
                    "box": [
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ],
                    "center": [
                        int((x1 + x2) / 2),
                        int((y1 + y2) / 2)
                    ],
                    "source": "rtdetr"
                    
                })

        elapsed = time.perf_counter() - start

        return {
            "objects": objects,
            "inference_time": elapsed,
            "inference_fps": 1.0 / max(elapsed, 0.000001),
            "timestamp": time.monotonic()
        }
