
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

        # Florence is not initialized at startup.
        self.florence_system = None
        self.florence_lock = threading.Lock()

        print("Hybrid perception ready.")
        print("RT-DETR: continuous")
        print("Florence-2: on-demand only")

    def update_fast(self, detections):
        return self.world.update_fast(detections)

    def get_objects(self):
        return self.world.snapshot()

    def request_florence(self, frame, query):
        """
        Called explicitly by the intelligence/LLM layer.

        Returns a Future. Does not block the caller.
        """

        if not query or not query.strip():
            raise ValueError("Florence query cannot be empty.")

        return self.florence_executor.submit(
            self._run_florence,
            frame.copy(),
            query.strip()
        )

    def _run_florence(self, frame, query):

        # Import and initialize only when first requested.
        with self.florence_lock:

            if self.florence_system is None:
                from perception.system import PerceptionSystem

                print("Initializing Florence-2 on demand...")

                self.florence_system = PerceptionSystem()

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
