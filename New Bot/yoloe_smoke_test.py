import argparse
import time

import cv2
import numpy as np
import torch

from perception.fast_detector import FastPerception


def main():
    parser = argparse.ArgumentParser(
        description="Load YOLOE and measure local inference throughput."
    )
    parser.add_argument(
        "--image",
        help="Optional local image path for checking real detections."
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Could not read image: {args.image}")
    else:
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        print("No --image supplied; using a blank frame for inference smoke test.")

    print(f"PyTorch: {torch.__version__}")
    print(f"GPU available: {torch.cuda.is_available()}")
    print(f"HIP runtime: {getattr(torch.version, 'hip', None)}")
    if torch.cuda.is_available():
        print(f"GPU device: {torch.cuda.get_device_name(0)}")

    detector = FastPerception()

    for _ in range(max(0, args.warmup)):
        detector.process(frame)

    timings = []
    last_result = None
    for _ in range(max(1, args.frames)):
        last_result = detector.process(frame)
        timings.append(last_result["inference_time"])

    average = sum(timings) / len(timings)
    ordered = sorted(timings)
    median = ordered[len(ordered) // 2]
    print(f"Model: {last_result['model']}")
    print(f"Backend: {last_result['backend']}")
    print(f"Device: {last_result['device']}")
    print(f"Detections on test image: {len(last_result['objects'])}")
    print(f"Average inference: {average * 1000:.1f} ms ({1.0 / average:.1f} FPS)")
    print(f"Median inference: {median * 1000:.1f} ms")
    print(
        "Instance masks returned:",
        sum(obj.get("mask") is not None for obj in last_result["objects"])
    )


if __name__ == "__main__":
    main()
