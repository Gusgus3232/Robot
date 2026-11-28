
import cv2
import numpy as np


class ObjectTracker:
    def __init__(self, scale=0.5, max_objects=15):
        self.scale = scale
        self.max_objects = max_objects
        self.objects = []
        self.next_id = 1

    def initialize(self, frame, detections):
        self.objects.clear()

        height, width = frame.shape[:2]

        small = cv2.resize(
            frame,
            None,
            fx=self.scale,
            fy=self.scale,
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        for detection in detections[:self.max_objects]:
            x1, y1, x2, y2 = detection.box

            x1 = int(x1 * self.scale)
            y1 = int(y1 * self.scale)
            x2 = int(x2 * self.scale)
            y2 = int(y2 * self.scale)

            x1 = max(0, min(x1, gray.shape[1] - 1))
            y1 = max(0, min(y1, gray.shape[0] - 1))
            x2 = max(x1 + 1, min(x2, gray.shape[1]))
            y2 = max(y1 + 1, min(y2, gray.shape[0]))

            roi = gray[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            template = roi.copy()

            self.objects.append({
                "id": self.next_id,
                "label": detection.label,
                "box": [x1, y1, x2, y2],
                "template": template,
                "lost": 0
            })

            self.next_id += 1

    def update(self, frame):
        small = cv2.resize(
            frame,
            None,
            fx=self.scale,
            fy=self.scale,
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        updated = []

        for obj in self.objects:
            x1, y1, x2, y2 = obj["box"]

            template = obj["template"]

            th, tw = template.shape

            search_radius = 35

            sx1 = max(0, x1 - search_radius)
            sy1 = max(0, y1 - search_radius)
            sx2 = min(gray.shape[1], x2 + search_radius)
            sy2 = min(gray.shape[0], y2 + search_radius)

            search = gray[sy1:sy2, sx1:sx2]

            if search.shape[0] < th or search.shape[1] < tw:
                continue

            result = cv2.matchTemplate(
                search,
                template,
                cv2.TM_CCOEFF_NORMED
            )

            _, score, _, location = cv2.minMaxLoc(result)

            if score < 0.55:
                obj["lost"] += 1

                if obj["lost"] < 5:
                    updated.append(obj)

                continue

            nx = sx1 + location[0]
            ny = sy1 + location[1]

            obj["box"] = [
                nx,
                ny,
                nx + tw,
                ny + th
            ]

            obj["lost"] = 0

            updated.append(obj)

        self.objects = updated

        return [
            {
                "id": obj["id"],
                "label": obj["label"],
                "box": [
                    int(obj["box"][0] / self.scale),
                    int(obj["box"][1] / self.scale),
                    int(obj["box"][2] / self.scale),
                    int(obj["box"][3] / self.scale)
                ]
            }
            for obj in self.objects
        ]

    def annotate(self, frame, tracked_objects):
        output = frame.copy()

        for obj in tracked_objects:
            x1, y1, x2, y2 = obj["box"]

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 180, 0),
                2
            )

            cv2.putText(
                output,
                f'{obj["label"]} #{obj["id"]}',
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 180, 0),
                1
            )

        return output
