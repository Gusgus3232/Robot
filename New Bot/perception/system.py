
import cv2
from PIL import Image

from perception.models.florence2 import Florence2Model


class PerceptionSystem:

    def __init__(self, backend=None):
        self.model = backend or Florence2Model()

    def prepare_image(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def detect(self, frame, query=None):
        image = self.prepare_image(frame)
        return self.model.detect(image, query=query)

    def describe(self, frame):
        image = self.prepare_image(frame)
        return self.model.describe(image)

    def annotate(self, frame, result):
        output = frame.copy()

        for detection in result.detections:
            x1, y1, x2, y2 = detection.box

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                detection.label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return output
