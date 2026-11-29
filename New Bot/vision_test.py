import time

import cv2

from perception.camera import Camera
from perception.fast_detector import FastPerception


CAMERA_URL = "http://192.168.0.85:8080/video"


def main():
    print("Initializing YOLOE + ByteTrack vision test...")
    camera = Camera(CAMERA_URL)
    detector = FastPerception()
    camera.connect()

    frame_count = 0
    fps = 0.0
    fps_started = time.perf_counter()
    latest_objects = []

    print("\nYOLOE + ByteTrack active. Press Q to quit.")
    try:
        while True:
            observation = camera.read()
            if observation is None or observation.image is None:
                continue

            frame = observation.image
            result = detector.process(frame)
            latest_objects = result.get("objects", [])
            frame_count += 1

            elapsed = time.perf_counter() - fps_started
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_started = time.perf_counter()

            for obj in latest_objects:
                box = obj.get("box")
                if not box or len(box) != 4:
                    continue
                x1, y1, x2, y2 = [int(value) for value in box]
                label = str(obj.get("label", "object"))
                confidence = float(obj.get("confidence", 0.0))
                track_id = obj.get("id", -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} #{track_id} {confidence:.2f}",
                    (x1, max(18, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                f"YOLOE + ByteTrack | {fps:.1f} FPS | {len(latest_objects)} objects",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("YOLOE + ByteTrack Vision Test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
