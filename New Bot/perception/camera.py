import time
import cv2

from robot.core.contracts import Observation


class Camera:
    """OpenCV camera transport with bounded stream reads and explicit recovery."""

    def __init__(self, source=0, open_timeout_ms=5000, read_timeout_ms=5000):
        self.source = source
        self.open_timeout_ms = int(open_timeout_ms)
        self.read_timeout_ms = int(read_timeout_ms)
        self.capture = None
        self.last_error = None
        self.last_read_timestamp = None
        self.consecutive_read_failures = 0

    def connect(self):
        self.disconnect()
        capture = cv2.VideoCapture()
        # FFmpeg honors these timeout properties for network streams. Backends
        # that do not support them may ignore them; runtime freshness still gates use.
        params = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms])
        try:
            if params and isinstance(self.source, str):
                opened = capture.open(self.source, cv2.CAP_FFMPEG, params)
                if not opened:
                    capture.release()
                    capture = cv2.VideoCapture()
                    opened = capture.open(self.source)
            else:
                opened = capture.open(self.source)
        except (TypeError, cv2.error):
            capture.release()
            capture = cv2.VideoCapture()
            opened = capture.open(self.source)
        if not opened or not capture.isOpened():
            capture.release()
            self.capture = None
            self.last_error = f"Could not open camera source: {self.source}"
            raise RuntimeError(self.last_error)
        self.capture = capture
        self.last_error = None
        self.consecutive_read_failures = 0
        print(f"Camera connected: {self.source}")

    def is_connected(self):
        return self.capture is not None and self.capture.isOpened()

    def read(self):
        if not self.is_connected():
            self.last_error = "Camera is not connected."
            raise RuntimeError(self.last_error)
        success, frame = self.capture.read()
        if not success or frame is None:
            self.consecutive_read_failures += 1
            self.last_error = "Camera stream returned no frame."
            return None
        timestamp = time.monotonic()
        self.last_read_timestamp = timestamp
        self.consecutive_read_failures = 0
        self.last_error = None
        return Observation(image=frame, timestamp=timestamp)

    def disconnect(self):
        capture, self.capture = self.capture, None
        if capture is not None:
            capture.release()

    def status(self):
        return {
            "connected": self.is_connected(),
            "last_error": self.last_error,
            "consecutive_read_failures": self.consecutive_read_failures,
            "last_read_timestamp": self.last_read_timestamp,
        }
