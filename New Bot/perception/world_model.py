import threading
import time


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


class ObjectWorldModel:
    """Short-lived scene memory populated exclusively by YOLOE + ByteTrack."""

    def __init__(self, merge_threshold=0.35, object_timeout=15.0, match_timeout=1.0):
        self.objects = {}
        self.track_mapping = {}
        self.next_id = 1
        self.merge_threshold = merge_threshold
        self.object_timeout = object_timeout
        self.match_timeout = match_timeout
        self.lock = threading.Lock()

    def _new_object(self, detection):
        object_id = self.next_id
        self.next_id += 1
        now = time.monotonic()
        self.objects[object_id] = {
            "id": object_id,
            "label": detection["label"],
            "confidence": detection["confidence"],
            "box": detection["box"],
            "center": detection["center"],
            "sources": ["yoloe"],
            "timestamp": now,
            "last_seen": now,
            "visible": True,
        }
        return object_id

    def _find_match(self, box):
        best_id = None
        best_score = self.merge_threshold
        now = time.monotonic()
        for object_id, obj in self.objects.items():
            if now - obj["last_seen"] > self.match_timeout:
                continue
            score = box_iou(box, obj["box"])
            if score > best_score:
                best_score, best_id = score, object_id
        return best_id

    def _update_object(self, object_id, detection):
        obj = self.objects[object_id]
        now = time.monotonic()
        obj.update({
            "label": detection["label"],
            "confidence": detection["confidence"],
            "box": detection["box"],
            "center": detection["center"],
            "timestamp": now,
            "last_seen": now,
            "visible": True,
        })

    def _prune(self):
        now = time.monotonic()
        expired = [
            object_id for object_id, obj in self.objects.items()
            if now - obj["last_seen"] > self.object_timeout
        ]
        for object_id in expired:
            del self.objects[object_id]
        self.track_mapping = {
            key: object_id for key, object_id in self.track_mapping.items()
            if object_id in self.objects
        }

    def update_fast(self, detections):
        with self.lock:
            self._prune()
            for obj in self.objects.values():
                obj["visible"] = False

            visible_ids = []
            for detection in detections:
                track_id = detection.get("id", -1)
                mapping_key = ("yoloe", track_id)
                object_id = (
                    self.track_mapping.get(mapping_key)
                    if isinstance(track_id, (int, float)) and track_id >= 0
                    else None
                )
                if object_id not in self.objects:
                    object_id = self._find_match(detection["box"])
                if object_id is None:
                    object_id = self._new_object(detection)
                else:
                    self._update_object(object_id, detection)

                visible_ids.append(object_id)
                if isinstance(track_id, (int, float)) and track_id >= 0:
                    self.track_mapping[mapping_key] = object_id

            return [dict(self.objects[object_id]) for object_id in visible_ids]

    def snapshot(self, visible_only=True):
        with self.lock:
            self._prune()
            return [
                dict(obj) for obj in self.objects.values()
                if not visible_only or obj["visible"]
            ]

    def memory_snapshot(self):
        return self.snapshot(visible_only=False)
