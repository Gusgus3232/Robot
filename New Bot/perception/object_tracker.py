
import cv2
import numpy as np


class FlowObjectTracker:
    def __init__(
        self,
        max_features=40,
        min_features=5,
        max_lost_frames=30
    ):
        self.objects = {}

        self.max_features = max_features
        self.min_features = min_features
        self.max_lost_frames = max_lost_frames

        self.lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        }

    def _get_features(self, gray, box):
        x1, y1, x2, y2 = map(int, box)

        height, width = gray.shape

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            return None

        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255

        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_features,
            qualityLevel=0.01,
            minDistance=5,
            mask=mask,
            blockSize=7
        )

    def add_object(self, frame, object_id, label, box):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        features = self._get_features(gray, box)

        if features is None or len(features) < self.min_features:
            print(f"Not enough tracking features for {label}")
            return False

        self.objects[object_id] = {
            "id": object_id,
            "label": label,
            "box": list(map(int, box)),
            "points": features,
            "previous_gray": gray,
            "lost_frames": 0,
            "source": "optical_flow"
        }

        return True

    def remove_object(self, object_id):
        self.objects.pop(object_id, None)

    def _update_one(self, obj, gray):
        previous_gray = obj["previous_gray"]
        points = obj["points"]

        if points is None or len(points) < 1:
            features = self._get_features(gray, obj["box"])
            obj["previous_gray"] = gray
            if features is not None and len(features) >= self.min_features:
                obj["points"] = features
                obj["lost_frames"] = 0
            else:
                obj["lost_frames"] += 1
            return None

        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            points,
            None,
            **self.lk_params
        )

        if next_points is None or status is None:
            # Re-seed inside the last known box rather than repeatedly trying
            # a permanently invalid optical-flow point set.
            features = self._get_features(gray, obj["box"])
            obj["previous_gray"] = gray
            if features is not None and len(features) >= self.min_features:
                obj["points"] = features
                obj["lost_frames"] = 0
            else:
                obj["lost_frames"] += 1
            return None

        valid = status.reshape(-1) == 1
        old_valid = points.reshape(-1, 2)[valid]
        new_valid = next_points.reshape(-1, 2)[valid]
        obj["previous_gray"] = gray

        if len(new_valid) < self.min_features:
            features = self._get_features(gray, obj["box"])
            if features is not None and len(features) >= self.min_features:
                obj["points"] = features
                obj["lost_frames"] = 0
            else:
                obj["lost_frames"] += 1
            return None

        # Estimate a partial affine transform so the box follows translation
        # AND apparent scale changes as the robot approaches the target.
        transform = None
        inlier_mask = None
        if len(old_valid) >= self.min_features:
            try:
                transform, inlier_mask = cv2.estimateAffinePartial2D(
                    old_valid,
                    new_valid,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3.0,
                    maxIters=1000,
                    confidence=0.95,
                    refineIters=10
                )
            except cv2.error:
                transform = None

        x1, y1, x2, y2 = obj["box"]
        if transform is not None:
            scale = float(np.hypot(transform[0, 0], transform[1, 0]))
            if (
                not np.all(np.isfinite(transform))
                or not 0.5 <= scale <= 2.0
            ):
                transform = None

        if transform is not None:
            corners = np.array([
                [x1, y1, 1.0],
                [x2, y1, 1.0],
                [x2, y2, 1.0],
                [x1, y2, 1.0]
            ], dtype=np.float32)
            moved = corners @ transform.T
            new_box = [
                int(round(float(np.min(moved[:, 0])))),
                int(round(float(np.min(moved[:, 1])))),
                int(round(float(np.max(moved[:, 0])))),
                int(round(float(np.max(moved[:, 1]))))
            ]

            # Prefer RANSAC inliers for the next update to reduce drift.
            if inlier_mask is not None:
                inliers = inlier_mask.reshape(-1).astype(bool)
                if int(np.count_nonzero(inliers)) >= self.min_features:
                    new_valid = new_valid[inliers]
        else:
            # Robust translation-only fallback when affine fitting is unstable.
            movement = np.median(new_valid - old_valid, axis=0)
            dx, dy = movement
            new_box = [
                int(round(x1 + dx)),
                int(round(y1 + dy)),
                int(round(x2 + dx)),
                int(round(y2 + dy))
            ]

        height, width = gray.shape
        new_box[0] = max(0, min(new_box[0], width - 1))
        new_box[1] = max(0, min(new_box[1], height - 1))
        new_box[2] = max(0, min(new_box[2], width))
        new_box[3] = max(0, min(new_box[3], height))

        if new_box[2] <= new_box[0] or new_box[3] <= new_box[1]:
            obj["lost_frames"] += 1
            return None

        obj["box"] = new_box
        obj["lost_frames"] = 0
        obj["points"] = new_valid.reshape(-1, 1, 2)

        if len(new_valid) < self.max_features // 2:
            extra = self._get_features(gray, new_box)
            if extra is not None:
                combined = np.concatenate(
                    [obj["points"], extra],
                    axis=0
                )
                obj["points"] = combined[:self.max_features]

        return {
            "id": obj["id"],
            "label": obj["label"],
            "box": list(new_box),
            "center": [
                (new_box[0] + new_box[2]) // 2,
                (new_box[1] + new_box[3]) // 2
            ],
            "source": obj["source"],
            "tracking": True
        }

    def update(self, frame, object_ids=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        updated_objects = []

        if object_ids is None:
            selected_ids = list(self.objects.keys())
        else:
            selected_ids = object_ids

        for object_id in selected_ids:
            obj = self.objects.get(object_id)

            if obj is None:
                continue

            result = self._update_one(obj, gray)

            if result is not None:
                updated_objects.append(result)

        expired = [
            object_id
            for object_id, obj in self.objects.items()
            if obj["lost_frames"] >= self.max_lost_frames
        ]

        for object_id in expired:
            print(f"Lost tracked object: {self.objects[object_id]['label']}")
            self.remove_object(object_id)

        return updated_objects
