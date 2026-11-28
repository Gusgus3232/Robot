
import time
import cv2

from robot.core.contracts import Observation


class Camera:
    def __init__(self, source=0):
        """
        source:
            0       = default computer webcam
            1       = second camera
            URL     = network camera stream
        """
        self.source = source
        self.capture = None

    def connect(self):
        self.capture = cv2.VideoCapture(self.source)

        if not self.capture.isOpened():
            self.capture.release()
            self.capture = None
            raise RuntimeError(
                f"Could not open camera source: {self.source}"
            )

        print(f"Camera connected: {self.source}")

    def read(self):
        if self.capture is None or not self.capture.isOpened():
            raise RuntimeError("Camera is not connected.")

        success, frame = self.capture.read()

        if not success:
            return None

        return Observation(
            image=frame,
            timestamp=time.monotonic()
        )

    def disconnect(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

        cv2.destroyAllWindows()
        print("Camera disconnected.")
