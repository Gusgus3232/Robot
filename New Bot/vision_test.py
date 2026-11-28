
import cv2
import time
import threading

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from perception.camera import Camera
from perception.fast_detector import FastPerception
from perception.object_tracker import FlowObjectTracker
from perception.world_model import ObjectWorldModel


CAMERA_URL = "http://192.168.0.85:8080/video"

DISCOVERY_INTERVAL = 15.0
FRAME_HISTORY_SIZE = 180


def main():
    print("Initializing AutonomousRobot hybrid perception...")

    camera = Camera(CAMERA_URL)

    fast_perception = FastPerception()
    tracker = FlowObjectTracker()
    world = ObjectWorldModel()

    fast_executor = ThreadPoolExecutor(max_workers=1)
    florence_executor = ThreadPoolExecutor(max_workers=1)

    fast_future = None
    florence_future = None

    florence_system = {"instance": None}

    frame_history = deque(maxlen=FRAME_HISTORY_SIZE)

    last_discovery_time = time.monotonic()

    def analyze_fast(frame):
        return fast_perception.process(frame)

    def analyze_florence(frame, timestamp):
        from perception.system import PerceptionSystem

        if florence_system["instance"] is None:
            print("\nLoading Florence-2...")
            florence_system["instance"] = PerceptionSystem()
            print("Florence-2 ready.")

        result = florence_system["instance"].detect(
            frame,
            query=None
        )

        return {
            "detections": [
                {
                    "label": detection.label,
                    "confidence": float(detection.confidence),
                    "box": [int(v) for v in detection.box],
                    "center": [int(v) for v in detection.center]
                }
                for detection in result.detections
            ],
            "timestamp": timestamp,
            "frame": frame
        }

    camera.connect()

    camera_frames = 0
    camera_fps = 0.0
    fps_timer = time.perf_counter()

    print("\nAutonomous hybrid perception active.")
    print("--------------------------------")
    print("RT-DETR: Continuous")
    print("Florence-2: Automatic discovery")
    print(f"Discovery interval: {DISCOVERY_INTERVAL} seconds")
    print("Q = Quit")
    print("--------------------------------")

    try:
        while True:
            observation = camera.read()

            if observation is None:
                continue

            frame = observation.image
            frame_timestamp = observation.timestamp

            # Save frames for synchronization with Florence.
            frame_history.append(
                (frame_timestamp, frame.copy())
            )

            # Update existing optical-flow tracks.
            tracked_objects = tracker.update(frame)

            if tracked_objects:
                world.update_tracked(tracked_objects)

            # Collect completed RT-DETR inference.
            if fast_future is not None and fast_future.done():
                try:
                    result = fast_future.result()
                    world.update_fast(result["objects"])

                except Exception as error:
                    print("RT-DETR error:", error)

                fast_future = None

            # Start RT-DETR whenever its worker is free.
            if fast_future is None:
                fast_future = fast_executor.submit(
                    analyze_fast,
                    frame.copy()
                )

            # Collect completed Florence discovery.
            if florence_future is not None and florence_future.done():
                try:
                    result = florence_future.result()

                    detections = result["detections"]
                    discovery_frame = result["frame"]
                    discovery_timestamp = result["timestamp"]

                    print(
                        f"\nFlorence discovered {len(detections)} objects."
                    )

                    for detection in detections:
                        object_id = world.register_discovered(
                            detection
                        )

                        # Avoid a second tracker for an object already
                        # actively handled by RT-DETR.
                        existing = next(
                            (
                                obj for obj in world.memory_snapshot()
                                if obj["id"] == object_id
                            ),
                            None
                        )

                        if existing is None:
                            continue

                        if "rtdetr" in existing["sources"]:
                            continue

                        added = tracker.add_object(
                            discovery_frame,
                            object_id,
                            detection["label"],
                            detection["box"]
                        )

                        if not added:
                            continue

                        # Replay every frame captured after the
                        # original Florence discovery frame.
                        for timestamp, history_frame in frame_history:
                            if timestamp <= discovery_timestamp:
                                continue

                            updates = tracker.update(
                                history_frame,
                                object_ids=[object_id]
                            )

                            if updates:
                                world.update_tracked(updates)

                    if not detections:
                        print("No objects discovered in this scan.")

                except Exception as error:
                    print("Florence discovery error:", error)

                florence_future = None

            # Schedule automatic Florence discovery.
            now = time.monotonic()

            if (
                florence_future is None
                and now - last_discovery_time >= DISCOVERY_INTERVAL
            ):
                print("\nStarting automatic Florence discovery...")

                florence_future = florence_executor.submit(
                    analyze_florence,
                    frame.copy(),
                    frame_timestamp
                )

                last_discovery_time = now

            # Camera FPS.
            camera_frames += 1
            now = time.perf_counter()

            if now - fps_timer >= 1.0:
                camera_fps = camera_frames / (now - fps_timer)
                camera_frames = 0
                fps_timer = now

            # Unified world model.
            objects = world.snapshot(visible_only=True)

            display = frame.copy()

            for obj in objects:
                x1, y1, x2, y2 = obj["box"]

                color = (
                    (255, 180, 0)
                    if "florence2" in obj["sources"]
                    else (0, 255, 0)
                )

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = f'{obj["label"]} #{obj["id"]}'

                cv2.putText(
                    display,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )

            status = (
                "Florence: Working"
                if florence_future is not None
                else "Florence: Waiting"
            )

            cv2.putText(
                display,
                f"Camera FPS: {camera_fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"World objects: {len(objects)}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                status,
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.imshow(
                "AutonomousRobot - Hybrid Perception",
                display
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        print("\nShutting down perception...")

        camera.disconnect()

        fast_executor.shutdown(wait=True)
        florence_executor.shutdown(wait=True)

        cv2.destroyAllWindows()

        print("Hybrid perception stopped.")


if __name__ == "__main__":
    main()
