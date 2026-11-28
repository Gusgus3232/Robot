
import threading
import time

from perception.camera import Camera


class PerceptionRuntime:
    def __init__(self, camera_source):
        self.camera = Camera(source=camera_source)

        self._frame = None
        self._frame_timestamp = 0.0
        self._frame_lock = threading.Lock()

        self._inference_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture_thread = None

        self._connected = False
        self._running = False
        self._error = None

        # Load the expensive vision model only when first needed.
        self._perception = None

    def start(self):
        if self._running:
            return

        self.camera.connect()

        self._stop_event.clear()
        self._connected = True
        self._running = True
        self._error = None

        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )
        self._capture_thread.start()

        print("[Perception] Camera runtime started.")

    def _capture_loop(self):
        while not self._stop_event.is_set():
            try:
                observation = self.camera.read()

                if observation is None or observation.image is None:
                    time.sleep(0.01)
                    continue

                with self._frame_lock:
                    self._frame = observation.image
                    self._frame_timestamp = observation.timestamp

            except Exception as error:
                self._error = str(error)
                print(f"[Perception] Camera error: {error}")
                break

        self._running = False
        self._connected = False

    def get_latest_frame(self):
        with self._frame_lock:
            if self._frame is None:
                return None

            return self._frame.copy()

    def get_observation(self):
        with self._frame_lock:
            if self._frame is None:
                return None

            return {
                "image": self._frame.copy(),
                "timestamp": self._frame_timestamp
            }

    def get_status(self):
        with self._frame_lock:
            age = None

            if self._frame_timestamp:
                age = time.monotonic() - self._frame_timestamp

        return {
            "connected": self._connected,
            "running": self._running,
            "has_frame": self._frame is not None,
            "frame_age_seconds": age,
            "error": self._error,
            "perception_model_loaded": self._perception is not None
        }

    def _get_perception(self):
        if self._perception is None:
            from perception.system import PerceptionSystem

            print("[Perception] Initializing visual model...")
            self._perception = PerceptionSystem()
            print("[Perception] Visual model ready.")

        return self._perception

    def describe_scene(self):
        observation = self.get_observation()

        if observation is None:
            raise RuntimeError("No camera frame is available.")

        with self._inference_lock:
            perception = self._get_perception()
            caption = perception.describe(observation["image"])

        return {
            "caption": caption,
            "timestamp": observation["timestamp"]
        }

    def inspect_visual_input(self, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A visual instruction is required.")

        observation = self.get_observation()

        if observation is None:
            raise RuntimeError("No camera frame is available.")

        with self._inference_lock:
            perception = self._get_perception()
            result = perception.detect(
                observation["image"],
                query=instruction
            )

        detections = []

        for detection in result.detections:
            detections.append({
                "label": detection.label,
                "confidence": detection.confidence,
                "box": detection.box,
                "center": detection.center,
                "source": detection.source
            })

        return {
            "instruction": instruction,
            "detections": detections,
            "timestamp": observation["timestamp"],
            "model": result.model
        }

    def stop(self):
        if not self._running and not self._connected:
            return

        self._stop_event.set()

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=3.0)

        self.camera.disconnect()

        self._running = False
        self._connected = False

        print("[Perception] Runtime stopped.")
