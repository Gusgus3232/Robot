
import sys
import time

from perception.camera import Camera


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"

    # Convert numeric camera sources into integers.
    if source.isdigit():
        source = int(source)

    camera = Camera(source)
    camera.connect()

    frame_count = 0
    start_time = time.monotonic()

    try:
        print("Camera running. Press Q in the video window to exit.")

        while True:
            observation = camera.read()

            if observation is None:
                print("Waiting for camera frame...")
                time.sleep(0.05)
                continue

            frame_count += 1
            elapsed = time.monotonic() - start_time

            if elapsed >= 2.0:
                fps = frame_count / elapsed
                print(f"Camera FPS: {fps:.1f}")
                frame_count = 0
                start_time = time.monotonic()

            import cv2
            cv2.imshow("AutonomousRobot Camera", observation.image)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.disconnect()


if __name__ == "__main__":
    main()
