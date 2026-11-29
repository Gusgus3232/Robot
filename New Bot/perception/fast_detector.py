import hashlib
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import supervision as sv
from ultralytics import YOLOE


class FastPerception:
    """Continuous text-prompted YOLOE instance segmentation + ByteTrack."""

    MODEL_NAME = "yoloe-26s-seg.pt"
    PROMPT_PROFILE_NAME = "robot_everyday_objects.npz"
    TEXT_ENCODER_NAME = "mobileclip2_b.ts"
    TEXT_ENCODER_URL = (
        "https://github.com/ultralytics/assets/releases/download/"
        "v8.4.0/mobileclip2_b.ts"
    )
    TEXT_ENCODER_SHA256 = (
        "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f"
    )

    # Canonical labels deliberately avoid near-duplicate synonyms. YOLOE's
    # text-prompted checkpoint returns these exact names, rather than choosing
    # an unrelated label from its 4,585-tag prompt-free vocabulary.
    CLASS_NAMES = [
        "person", "dog", "cat", "bird", "horse", "cow", "sheep", "goat",
        "pig", "rabbit", "squirrel", "deer", "bear", "car", "truck", "bus",
        "motorcycle", "bicycle", "scooter", "train", "airplane", "boat",
        "traffic light", "stop sign", "fire hydrant", "street sign",
        "chair", "armchair", "office chair", "sofa",
        "stool", "bench", "table", "dining table", "desk", "coffee table",
        "nightstand", "bookshelf", "cabinet", "dresser", "wardrobe", "shelf",
        "door", "window", "stairs", "ladder", "ramp", "railing",
        "wall", "floor", "ceiling", "roof", "fence", "gate",
        "piano", "guitar", "drum", "violin",
        "cello", "trumpet", "saxophone", "flute", "microphone", "speaker",
        "headphones", "television", "computer monitor", "computer", "laptop",
        "computer keyboard", "mouse", "mobile phone", "tablet", "camera",
        "remote control",
        "refrigerator", "oven", "microwave", "stove", "dishwasher",
        "washing machine", "clothes dryer", "toaster", "coffee maker",
        "electric kettle", "sink", "bathtub", "toilet", "shower",
        "lamp", "ceiling fan", "fan", "air conditioner", "heater",
        "bed", "mattress", "pillow", "blanket", "rug", "carpet", "curtain",
        "mirror", "picture frame", "plant", "potted plant", "vase", "clock",
        "backpack", "handbag", "suitcase", "box", "cardboard box", "bottle",
        "cup", "mug", "drinking glass", "bowl", "plate", "fork", "knife",
        "spoon", "frying pan", "cooking pot",
        "book", "notebook", "paper", "pen", "pencil", "scissors", "stapler",
        "hammer", "screwdriver", "wrench", "power drill", "toolbox",
        "shoe", "hat", "jacket", "shirt", "pants", "glasses",
        "ball", "toy", "teddy bear", "fire extinguisher"
    ]

    def __init__(self, model_path=None):
        print("Initializing text-prompted YOLOE perception...")

        if model_path is None:
            local_app_data = Path(
                os.environ.get(
                    "LOCALAPPDATA",
                    str(Path.home() / "AppData" / "Local")
                )
            )
            model_dir = local_app_data / "AutonomousRobot" / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / self.MODEL_NAME
        else:
            model_path = Path(model_path).expanduser().resolve()
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_dir = model_path.parent

        self.model_path = model_path
        self.model_dir = model_dir
        self.prompt_profile_path = model_dir / self.PROMPT_PROFILE_NAME
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.device_name = "CPU"
        self.hip_version = getattr(torch.version, "hip", None)

        if self.device == 0:
            try:
                self.device_name = torch.cuda.get_device_name(0)
            except Exception:
                self.device_name = "GPU device 0"

        self.backend = "ROCm/HIP" if self.hip_version else (
            "CUDA" if self.device == 0 else "CPU"
        )

        print(f"Model location: {self.model_path}")
        print(f"YOLOE device: {self.device} ({self.device_name})")
        if self.hip_version:
            print(f"AMD ROCm/HIP runtime: {self.hip_version}")
        elif self.device == 0:
            print("GPU backend: CUDA-compatible PyTorch runtime")

        print(f"Loading {self.MODEL_NAME}...")
        self.model = YOLOE(str(self.model_path))
        self._configure_prompts()

        self.tracker = sv.ByteTrack(
            frame_rate=30,
            lost_track_buffer=30
        )

        self.image_size = max(
            320, int(os.environ.get("ROBOT_YOLOE_IMAGE_SIZE", "640"))
        )
        self.confidence = float(
            os.environ.get("ROBOT_YOLOE_CONFIDENCE", "0.18")
        )
        self.max_detections = max(
            1, int(os.environ.get("ROBOT_YOLOE_MAX_DETECTIONS", "100"))
        )
        self.use_half = (
            self.device != "cpu"
            and os.environ.get("ROBOT_YOLOE_HALF", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )

        print(
            f"YOLOE ready: {len(self.CLASS_NAMES)} prompted classes, "
            f"imgsz={self.image_size}, conf={self.confidence:.2f}, "
            f"half={self.use_half}"
        )
        print("ByteTrack ready.")

    def _ensure_text_encoder(self):
        """Download MobileCLIP2 into the writable per-user model cache."""
        encoder_path = self.model_dir / self.TEXT_ENCODER_NAME
        if encoder_path.is_file():
            if encoder_path.stat().st_size > 200_000_000:
                return encoder_path
            print("[YOLOE] Removing incomplete MobileCLIP2 encoder file.")
            encoder_path.unlink()

        print(
            "[YOLOE] Downloading the 242 MB MobileCLIP2 text encoder "
            f"to {encoder_path}. This is a one-time setup."
        )
        temporary_path = None
        digest = hashlib.sha256()
        try:
            request = urllib.request.Request(
                self.TEXT_ENCODER_URL,
                headers={"User-Agent": "AutonomousRobot/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    prefix=".mobileclip2-",
                    suffix=".part",
                    dir=str(self.model_dir),
                    delete=False
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        temporary_file.write(chunk)
                        digest.update(chunk)

            actual_hash = digest.hexdigest()
            if actual_hash != self.TEXT_ENCODER_SHA256:
                raise RuntimeError(
                    "MobileCLIP2 download checksum mismatch; "
                    "the incomplete file was discarded."
                )

            os.replace(temporary_path, encoder_path)
            temporary_path = None
            print("[YOLOE] MobileCLIP2 text encoder downloaded and verified.")
            return encoder_path
        except Exception:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _configure_prompts(self):
        """Load cached text embeddings, generating them once on first run."""
        if self.prompt_profile_path.is_file():
            try:
                self.model.load_prompt_embeddings(str(self.prompt_profile_path))
                print(
                    f"Loaded cached YOLOE text prompts: "
                    f"{self.prompt_profile_path}"
                )
                return
            except Exception as error:
                print(
                    f"[YOLOE] Cached prompt profile could not be loaded "
                    f"({error}); rebuilding it."
                )

        print("[YOLOE] Preparing everyday-object text prompts.")
        self._ensure_text_encoder()

        # Ultralytics currently looks for mobileclip2_b.ts in the process
        # working directory. Temporarily use our writable model cache so its
        # loader finds the verified file instead of writing a .part file into
        # a potentially protected project/launch directory.
        original_cwd = Path.cwd()
        try:
            os.chdir(self.model_dir)
            self.model.set_classes(self.CLASS_NAMES)
        finally:
            os.chdir(original_cwd)

        try:
            self.model.save_prompt_embeddings(str(self.prompt_profile_path))
            print(f"[YOLOE] Saved reusable text prompts: {self.prompt_profile_path}")
        except Exception as error:
            # Detection remains usable even if the cache cannot be written.
            print(f"[YOLOE] Could not cache prompt embeddings: {error}")

    @staticmethod
    def _crop_instance_mask(mask, box, frame_shape):
        if mask is None:
            return None

        height, width = frame_shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        mask = np.asarray(mask)
        if mask.ndim != 2:
            return None
        if mask.shape != (height, width):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )
        return (mask[y1:y2, x1:x2] > 0)

    def process(self, frame):
        start = time.perf_counter()

        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            max_det=self.max_detections,
            device=self.device,
            quantize=16 if self.use_half else None,
            retina_masks=False,
            verbose=False
        )
        result = results[0]
        detections = sv.Detections.from_ultralytics(result)
        tracked = self.tracker.update_with_detections(detections)

        objects = []
        if tracked.class_id is not None:
            height, width = frame.shape[:2]
            masks = getattr(tracked, "mask", None)
            if masks is None:
                masks = getattr(detections, "mask", None)

            for i in range(len(tracked)):
                x1, y1, x2, y2 = tracked.xyxy[i]
                box = [
                    max(0, int(round(x1))),
                    max(0, int(round(y1))),
                    min(width, int(round(x2))),
                    min(height, int(round(y2)))
                ]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue

                class_id = int(tracked.class_id[i])
                names = result.names
                label = (
                    names.get(class_id, str(class_id))
                    if isinstance(names, dict)
                    else names[class_id]
                )
                confidence = (
                    float(tracked.confidence[i])
                    if tracked.confidence is not None
                    else 0.0
                )
                track_id = (
                    int(tracked.tracker_id[i])
                    if tracked.tracker_id is not None
                    else -1
                )

                instance_mask = None
                if masks is not None and i < len(masks):
                    instance_mask = self._crop_instance_mask(
                        masks[i], box, frame.shape
                    )

                objects.append({
                    "id": track_id,
                    "label": str(label),
                    "confidence": confidence,
                    "box": box,
                    "center": [
                        (box[0] + box[2]) // 2,
                        (box[1] + box[3]) // 2
                    ],
                    "mask": instance_mask,
                    "source": "yoloe"
                })

        elapsed = time.perf_counter() - start
        return {
            "objects": objects,
            "inference_time": elapsed,
            "inference_fps": 1.0 / max(elapsed, 0.000001),
            "timestamp": time.monotonic(),
            "model": "YOLOE-26s text-prompted segmentation",
            "device": self.device_name,
            "backend": self.backend
        }
