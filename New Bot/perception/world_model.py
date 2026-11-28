
import time
import threading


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

    return intersection / union if union > 0 else 0.0


class ObjectWorldModel:
    def __init__(
        self,
        merge_threshold=0.35,
        object_timeout=15.0,
        match_timeout=1.0
    ):
        self.objects = {}
        self.track_mapping = {}
        self.next_id = 1

        self.merge_threshold = merge_threshold
        self.object_timeout = object_timeout
        self.match_timeout = match_timeout

        self.lock = threading.Lock()

    def _new_object(self, detection, source):
        object_id = self.next_id
        self.next_id += 1

        now = time.monotonic()

        self.objects[object_id] = {
            "id": object_id,
            "label": detection["label"],
            "confidence": detection["confidence"],
            "box": detection["box"],
            "center": detection["center"],
            "sources": [source],
            "timestamp": now,
            "last_seen": now,
            "visible": source == "rtdetr"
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
                best_score = score
                best_id = object_id

        return best_id

    def _update_object(self, object_id, detection, source):
        obj = self.objects[object_id]

        if source == "florence2":
            obj["label"] = detection["label"]
        elif "florence2" not in obj["sources"]:
            obj["label"] = detection["label"]

        now = time.monotonic()

        obj["confidence"] = detection["confidence"]
        obj["box"] = detection["box"]
        obj["center"] = detection["center"]
        obj["timestamp"] = now
        obj["last_seen"] = now

        if source not in obj["sources"]:
            obj["sources"].append(source)

    def _prune(self):
        now = time.monotonic()

        expired = [
            oid for oid, obj in self.objects.items()
            if now - obj["last_seen"] > self.object_timeout
        ]

        for oid in expired:
            del self.objects[oid]

        expired_mappings = [
            key for key, oid in self.track_mapping.items()
            if oid not in self.objects
        ]

        for key in expired_mappings:
            del self.track_mapping[key]

    def update_fast(self, detections):
        with self.lock:
            self._prune()

            for obj in self.objects.values():
                obj["visible"] = False

            visible_ids = []

            for detection in detections:
                track_id = detection["id"]
                mapping_key = ("rtdetr", track_id)

                object_id = None

                if track_id >= 0:
                    object_id = self.track_mapping.get(mapping_key)

                if object_id not in self.objects:
                    object_id = self._find_match(detection["box"])

                if object_id is None:
                    object_id = self._new_object(
                        detection, "rtdetr"
                    )
                else:
                    self._update_object(
                        object_id, detection, "rtdetr"
                    )

                self.objects[object_id]["visible"] = True
                visible_ids.append(object_id)

                if track_id >= 0:
                    self.track_mapping[mapping_key] = object_id

            return [
                dict(self.objects[oid])
                for oid in visible_ids
            ]

    def update_florence(self, detections):
        with self.lock:
            self._prune()

            for detection in detections:
                object_id = self._find_match(detection["box"])

                if object_id is None:
                    self._new_object(
                        detection, "florence2"
                    )
                else:
                    self._update_object(
                        object_id, detection, "florence2"
                    )

    def register_discovered(self, detection):
        """Register one object discovered by Florence-2."""
        with self.lock:
            self._prune()

            object_id = self._find_match(detection["box"])

            if object_id is None:
                object_id = self._new_object(
                    detection, "florence2"
                )
            else:
                self._update_object(
                    object_id, detection, "florence2"
                )

            return object_id

    def update_tracked(self, tracked_objects):
        """Update positions of objects tracked by optical flow."""
        with self.lock:
            self._prune()

            updated = []

            for detection in tracked_objects:
                object_id = detection["id"]

                if object_id not in self.objects:
                    continue

                obj = self.objects[object_id]
                now = time.monotonic()

                obj["box"] = detection["box"]
                obj["center"] = detection["center"]
                obj["timestamp"] = now
                obj["last_seen"] = now
                obj["visible"] = True

                if "flow" not in obj["sources"]:
                    obj["sources"].append("flow")

                updated.append(dict(obj))

            return updated

    def snapshot(self, visible_only=True):
        with self.lock:
            self._prune()

            return [
                dict(obj)
                for obj in self.objects.values()
                if not visible_only or obj["visible"]
            ]

    def memory_snapshot(self):
        return self.snapshot(visible_only=False)
