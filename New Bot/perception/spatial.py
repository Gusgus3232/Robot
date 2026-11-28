
import threading
import time


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


class SpatialWorldModel:
    def __init__(self, memory_seconds=10.0):
        self.objects = {}
        self.next_id = 1
        self.memory_seconds = memory_seconds
        self.lock = threading.Lock()

    def update(self, target_detections, obstacle_detections, width, height):
        now = time.monotonic()
        observations = []

        for detection in target_detections:
            observations.append({
                **detection,
                "role": "target"
            })

        for detection in obstacle_detections:
            observations.append({
                **detection,
                "role": "obstacle"
            })

        with self.lock:
            for obj in self.objects.values():
                obj["visible"] = False

            for detection in observations:
                box = detection.get("box")

                if not box or len(box) != 4:
                    continue

                x1, y1, x2, y2 = box

                normalized_box = [
                    x1 / width,
                    y1 / height,
                    x2 / width,
                    y2 / height
                ]

                best_id = None
                best_score = 0.25

                for object_id, existing in self.objects.items():
                    if existing["role"] != detection["role"]:
                        continue

                    if now - existing["last_seen"] > 1.5:
                        continue

                    score = box_iou(
                        normalized_box,
                        existing["box"]
                    )

                    if score > best_score:
                        best_score = score
                        best_id = object_id

                if best_id is None:
                    best_id = self.next_id
                    self.next_id += 1

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                self.objects[best_id] = {
                    "id": best_id,
                    "label": detection.get("label", "unknown"),
                    "role": detection["role"],
                    "confidence": detection.get("confidence", 0),
                    "box": normalized_box,
                    "center": [
                        center_x / width,
                        center_y / height
                    ],
                    "area_ratio": (
                        max(0, x2 - x1) *
                        max(0, y2 - y1)
                    ) / (width * height),
                    "visible": True,
                    "last_seen": now
                }

            expired = [
                object_id
                for object_id, obj in self.objects.items()
                if now - obj["last_seen"] > self.memory_seconds
            ]

            for object_id in expired:
                del self.objects[object_id]

            return [
                dict(obj)
                for obj in self.objects.values()
                if obj["visible"]
            ]

    def snapshot(self):
        with self.lock:
            return [
                dict(obj)
                for obj in self.objects.values()
            ]
