
from concurrent.futures import ThreadPoolExecutor
import threading

from perception.world_model import ObjectWorldModel


class HybridPerception:

    def __init__(self):
        self.world = ObjectWorldModel()

        # Separate worker dedicated to Florence-2.
        self.florence_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="Florence"
        )

        # Florence is initialized asynchronously by PerceptionRuntime.start().
        self.florence_system = None
        self.florence_lock = threading.Lock()

        print("Hybrid perception ready.")
        print("RT-DETR: continuous")
        print("Florence-2: background preload + on-demand detection")

    def update_fast(self, detections):
        return self.world.update_fast(detections)

    def get_objects(self):
        return self.world.snapshot()

    def preload_florence(self):
        """Initialize Florence in the background before a target needs it."""
        return self.florence_executor.submit(self._ensure_florence)

    def _ensure_florence(self):
        with self.florence_lock:
            if self.florence_system is None:
                from perception.system import PerceptionSystem

                print("Initializing Florence-2 in background...")
                self.florence_system = PerceptionSystem()
                device = getattr(
                    getattr(self.florence_system, "model", None),
                    "device",
                    "unknown"
                )
                print(f"Florence-2 ready on {device}.")
        return self.florence_system

    def request_florence(self, frame, query):
        """
        Submit open-vocabulary detection without blocking the caller.

        The single worker serializes model access and also performs startup
        preloading, preventing concurrent Florence model initialization.
        """
        if not query or not query.strip():
            raise ValueError("Florence query cannot be empty.")

        return self.florence_executor.submit(
            self._run_florence,
            frame.copy(),
            query.strip()
        )

    def _run_florence(self, frame, query):
        self._ensure_florence()

        print(f"Florence-2 query: {query}")

        result = self.florence_system.detect(
            frame,
            query=query
        )

        detections = []

        for detection in result.detections:

            x1, y1, x2, y2 = detection.box

            detections.append({
                "label": detection.label,
                "confidence": float(detection.confidence),
                "box": [
                    int(x1), int(y1), int(x2), int(y2)
                ],
                "center": [
                    int((x1 + x2) / 2),
                    int((y1 + y2) / 2)
                ]
            })

        objects = self.world.update_florence(detections)

        print(
            f"Florence-2 completed: "
            f"{len(detections)} detections"
        )

        return {
            "query": query,
            "detections": detections,
            "objects": objects
        }

    def close(self):
        self.florence_executor.shutdown(
            wait=False,
            cancel_futures=True
        )
