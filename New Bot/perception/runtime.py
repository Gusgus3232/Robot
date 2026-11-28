import os
import threading
import time

import cv2
import numpy as np

from perception.camera import Camera
from perception.hybrid import HybridPerception
from perception.object_tracker import FlowObjectTracker


COLOR_RANGES = {
    "red": (((0, 80, 50), (10, 255, 255)), ((170, 80, 50), (180, 255, 255))),
    "orange": (((8, 90, 70), (22, 255, 255)),),
    "yellow": (((20, 80, 70), (38, 255, 255)),),
    "green": (((36, 55, 45), (88, 255, 255)),),
    "blue": (((90, 65, 45), (135, 255, 255)),),
    "purple": (((125, 45, 35), (160, 255, 255)),),
    "black": (((0, 0, 0), (180, 255, 55)),),
    "white": (((0, 0, 185), (180, 55, 255)),),
}

COLOR_WORDS = set(COLOR_RANGES)


class PerceptionRuntime:
    """Live camera, YOLOE scene perception, on-demand Florence, and flow tracking."""

    def __init__(self, camera_source):
        self.camera = Camera(source=camera_source)

        self._frame = None
        self._frame_timestamp = 0.0
        self._frame_lock = threading.Lock()
        self._fast_snapshot_lock = threading.Lock()
        self._fast_snapshot = None

        self._inference_lock = threading.Lock()
        self._tracking_lock = threading.Lock()
        self._tracking_last_timestamp = {}
        self._tracking_loop_last_timestamp = 0.0
        self._tracking_debug_snapshot_lock = threading.Lock()
        self._tracking_debug_snapshot = None
        self._stop_event = threading.Event()
        self._capture_thread = None
        self._fast_thread = None
        self._tracking_thread = None
        self._debug_thread = None
        self._debug_enabled = os.environ.get(
            "ROBOT_SHOW_DETECTION_WINDOW", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}

        self._connected = False
        self._running = False
        self._error = None

        self._hybrid = HybridPerception()
        self._flow_tracker = FlowObjectTracker()
        self._tracked_cache = {}
        self._fast_perception = None
        self._fast_ready = threading.Event()
        self._fast_frame_ready = threading.Event()
        self._fast_error = None
        self._fast_inference_time = None
        self._fast_fps = None
        self._fast_last_timestamp = 0.0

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
            name="robot-camera-capture",
            daemon=True
        )
        self._capture_thread.start()

        self._fast_thread = threading.Thread(
            target=self._fast_loop,
            name="robot-fast-perception",
            daemon=True
        )
        self._fast_thread.start()

        self._tracking_thread = threading.Thread(
            target=self._tracking_loop,
            name="robot-optical-flow-tracker",
            daemon=True
        )
        self._tracking_thread.start()

        if self._debug_enabled:
            self._debug_thread = threading.Thread(
                target=self._debug_view_loop,
                name="robot-detection-debug-view",
                daemon=True
            )
            self._debug_thread.start()

        print("[Perception] Camera runtime started.")
        if self._debug_enabled:
            print("[Perception] Bounding-box debug window enabled (press Q to close it).")
        print("[Perception] YOLOE prompt-free segmentation + ByteTrack loading in background.")
        print("[Perception] Florence-2 remains an on-demand fallback; it is not loaded on the live perception path.")
        print("[Perception] Optical-flow tracker ready.")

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

    def _fast_loop(self):
        try:
            from perception.fast_detector import FastPerception
            self._fast_perception = FastPerception()
            self._fast_ready.set()
        except Exception as error:
            self._fast_error = str(error)
            self._fast_ready.set()
            print(f"[Perception] YOLOE unavailable: {error}")
            return

        while not self._stop_event.is_set():
            observation = self.get_observation()
            if observation is None:
                time.sleep(0.02)
                continue

            timestamp = observation["timestamp"]
            if timestamp <= self._fast_last_timestamp:
                time.sleep(0.005)
                continue

            try:
                result = self._fast_perception.process(observation["image"])
                fast_objects = [
                    dict(obj) for obj in result.get("objects", [])
                ]
                self._hybrid.update_fast(fast_objects)
                # Keep detections and their source frame together. Navigation
                # must never initialize a tracker from a box produced on a
                # different camera frame.
                with self._fast_snapshot_lock:
                    self._fast_snapshot = {
                        "image": observation["image"].copy(),
                        "timestamp": timestamp,
                        "objects": fast_objects
                    }
                self._fast_error = None
                self._fast_frame_ready.set()
                self._fast_inference_time = result.get("inference_time")
                self._fast_fps = result.get("inference_fps")
                self._fast_last_timestamp = timestamp
            except Exception as error:
                self._fast_error = str(error)
                print(f"[Perception] Fast detector error: {error}")
                time.sleep(0.1)

    def _debug_view_loop(self):
        """Show detector and flow boxes on their own exact source frames."""
        detector_window = "Robot Vision - Detector"
        flow_window = "Robot Vision - Optical Flow"
        try:
            while not self._stop_event.is_set():
                detector_snapshot = self.get_fast_snapshot()
                if detector_snapshot is not None:
                    display = detector_snapshot["image"]
                    height, width = display.shape[:2]

                    for obj in detector_snapshot["objects"]:
                        box = obj.get("box")
                        if not box or len(box) != 4:
                            continue
                        x1, y1, x2, y2 = [int(value) for value in box]
                        label = str(obj.get("label", "object"))
                        confidence = float(obj.get("confidence", 0.0))
                        track_id = obj.get("id", -1)
                        color = (0, 220, 0)
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        caption = f"{label} #{track_id} {confidence:.2f}"
                        cv2.putText(
                            display, caption, (x1, max(18, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                            cv2.LINE_AA
                        )

                    age = max(
                        0.0,
                        time.monotonic() - detector_snapshot["timestamp"]
                    )
                    status = (
                        f"YOLOE: {len(detector_snapshot['objects'])} objects | "
                        f"Frame age: {age:.2f}s"
                    )
                    cv2.rectangle(
                        display, (0, 0), (width, 30), (25, 25, 25), -1
                    )
                    cv2.putText(
                        display, status, (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1, cv2.LINE_AA
                    )
                    cv2.imshow(detector_window, display)

                with self._tracking_debug_snapshot_lock:
                    flow_snapshot = self._tracking_debug_snapshot
                    if flow_snapshot is not None:
                        flow_snapshot = {
                            "image": flow_snapshot["image"].copy(),
                            "timestamp": flow_snapshot["timestamp"],
                            "objects": [
                                dict(item)
                                for item in flow_snapshot["objects"]
                            ]
                        }

                if flow_snapshot is not None:
                    display = flow_snapshot["image"]
                    height, width = display.shape[:2]
                    for item in flow_snapshot["objects"]:
                        box = item.get("box")
                        if not box or len(box) != 4:
                            continue
                        x1, y1, x2, y2 = [int(value) for value in box]
                        color = (255, 180, 0)
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        caption = (
                            f"FLOW: {item.get('label', 'target')} "
                            f"[{item.get('source', 'optical_flow')}]"
                        )
                        cv2.putText(
                            display, caption, (x1, max(18, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                            cv2.LINE_AA
                        )

                    age = max(
                        0.0,
                        time.monotonic() - flow_snapshot["timestamp"]
                    )
                    cv2.rectangle(
                        display, (0, 0), (width, 30), (25, 25, 25), -1
                    )
                    cv2.putText(
                        display, f"Optical flow frame age: {age:.2f}s",
                        (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1, cv2.LINE_AA
                    )
                    cv2.imshow(flow_window, display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print(
                        "[Perception] Bounding-box debug windows closed by user."
                    )
                    break
                time.sleep(0.01)
        except Exception as error:
            print(
                f"[Perception] Bounding-box debug window unavailable: {error}"
            )
        finally:
            for window_name in (detector_window, flow_window):
                try:
                    cv2.destroyWindow(window_name)
                except Exception:
                    pass

    def _tracking_loop(self):
        """Advance optical flow once for every newly captured camera frame."""
        while not self._stop_event.is_set():
            with self._frame_lock:
                if (
                    self._frame is None
                    or self._frame_timestamp <= self._tracking_loop_last_timestamp
                ):
                    observation = None
                else:
                    observation = {
                        "image": self._frame.copy(),
                        "timestamp": self._frame_timestamp
                    }

            if observation is None:
                time.sleep(0.002)
                continue

            timestamp = observation["timestamp"]
            with self._tracking_lock:
                object_ids = list(self._tracking_last_timestamp.keys())
                tracked_items = []

                if object_ids:
                    try:
                        updated = self._flow_tracker.update(
                            observation["image"],
                            object_ids=object_ids
                        )
                    except Exception as error:
                        # A single OpenCV failure must not permanently kill
                        # the background tracking worker.
                        print(
                            "[Perception] Optical-flow update failed: "
                            f"{type(error).__name__}: {error}"
                        )
                        updated = []

                    updated_by_id = {
                        item["id"]: item for item in updated
                    }

                    for object_id in object_ids:
                        self._tracking_last_timestamp[object_id] = timestamp
                        tracked = updated_by_id.get(object_id)
                        if tracked is None:
                            self._tracked_cache[object_id] = None
                            continue

                        previous = self._tracked_cache.get(object_id) or {}
                        result = {
                            **previous,
                            **tracked,
                            "confidence": previous.get("confidence", 0.0),
                            "source": tracked.get(
                                "source", "optical_flow"
                            ),
                            "tracking": True,
                            "_frame_timestamp": timestamp
                        }
                        result.pop("_tracking_frame", None)
                        self._tracked_cache[object_id] = result
                        tracked_items.append(dict(result))

            self._tracking_loop_last_timestamp = timestamp
            with self._tracking_debug_snapshot_lock:
                self._tracking_debug_snapshot = {
                    "image": observation["image"],
                    "timestamp": timestamp,
                    "objects": tracked_items
                }

            time.sleep(0.001)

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

    def wait_for_fast_model(self, timeout=120.0):
        timeout = max(0.0, float(timeout))
        started = time.monotonic()
        if not self._fast_ready.wait(timeout=timeout):
            return False
        if self._fast_error is not None:
            return False
        remaining = max(0.0, timeout - (time.monotonic() - started))
        return self._fast_frame_ready.wait(timeout=remaining) and self._fast_error is None

    def get_fast_objects(self):
        return self._hybrid.get_objects()

    def get_fast_snapshot(self):
        """Return one coherent detector result and the exact frame it analyzed."""
        with self._fast_snapshot_lock:
            snapshot = self._fast_snapshot
            if snapshot is None:
                return None
            return {
                "image": snapshot["image"].copy(),
                "timestamp": snapshot["timestamp"],
                "objects": [dict(obj) for obj in snapshot["objects"]]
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
            "fast_model_loaded": self._fast_perception is not None,
            "fast_model_name": (
                getattr(self._fast_perception, "MODEL_NAME", None)
                if self._fast_perception is not None else None
            ),
            "fast_device": (
                getattr(self._fast_perception, "device_name", None)
                if self._fast_perception is not None else None
            ),
            "fast_backend": (
                getattr(self._fast_perception, "backend", None)
                if self._fast_perception is not None else None
            ),
            "fast_model_ready": (
                self._fast_ready.is_set()
                and self._fast_frame_ready.is_set()
                and self._fast_error is None
            ),
            "fast_model_error": self._fast_error,
            "fast_detection_age_seconds": (
                time.monotonic() - self._fast_last_timestamp
                if self._fast_last_timestamp else None
            ),
            "fast_inference_seconds": self._fast_inference_time,
            "fast_inference_fps": self._fast_fps,
            "fast_objects": len(self.get_fast_objects()),
            "florence_loaded": self._hybrid.florence_system is not None,
            "flow_tracked_objects": len(self._flow_tracker.objects)
        }

    @staticmethod
    def _query_parts(query):
        words = [
            word.strip(".,!?;:").lower()
            for word in str(query).lower().split()
        ]
        return [word for word in words if word not in {
            "the", "a", "an", "that", "this", "over", "there",
            "here", "please", "near", "in", "front", "of", "you",
            "ahead", "find", "look", "for", "object", "objects",
            "on", "under", "above", "below", "beside", "next", "to",
            "with", "and", "or", "is", "are", "do", "does", "what",
            "where", "show", "me", "see", "there"
        }]

    @staticmethod
    def _color_match(frame, box, color, object_mask=None):
        ranges = COLOR_RANGES.get(color)
        if not ranges:
            return True

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [int(value) for value in box]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return False

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        valid_pixels = None
        if object_mask is not None:
            valid_pixels = np.asarray(object_mask, dtype=np.uint8)
            if valid_pixels.shape != hsv.shape[:2]:
                valid_pixels = cv2.resize(
                    valid_pixels,
                    (hsv.shape[1], hsv.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )
            valid_pixels = valid_pixels > 0

        samples = hsv[valid_pixels] if valid_pixels is not None else hsv.reshape(-1, 3)
        if samples.size == 0:
            return False

        matched = 0
        for lower, upper in ranges:
            lower = np.asarray(lower, dtype=np.uint8)
            upper = np.asarray(upper, dtype=np.uint8)
            matched += int(np.count_nonzero(
                np.all((samples >= lower) & (samples <= upper), axis=1)
            ))
        ratio = float(matched) / float(len(samples))
        return ratio >= 0.06

    def _matches_query(self, obj, query, frame):
        parts = self._query_parts(query)
        label = str(obj.get("label", "")).lower()
        colors = [word for word in parts if word in COLOR_WORDS]
        nouns = [word for word in parts if word not in COLOR_WORDS]

        if nouns and not any(
            word == label or word in label or label in word
            for word in nouns
        ):
            return False

        if colors and not all(
            self._color_match(
                frame, obj.get("box", []), color, obj.get("mask")
            )
            for color in colors
        ):
            return False

        return True

    def reanchor_tracking_from_fast(self, tracking_id, query, reference_box):
        """Reinitialize optical flow from a fresh YOLOE detection near its last box.

        This uses the already-running detector snapshot, so it does not launch
        another model or wait for Florence.
        """
        snapshot = self.get_fast_snapshot()
        if snapshot is None or time.monotonic() - snapshot["timestamp"] > 1.5:
            return None

        frame = snapshot["image"]
        try:
            rx1, ry1, rx2, ry2 = [float(v) for v in reference_box]
        except (TypeError, ValueError):
            return None

        ref_width = max(1.0, rx2 - rx1)
        ref_height = max(1.0, ry2 - ry1)
        ref_cx = (rx1 + rx2) / 2.0
        ref_cy = (ry1 + ry2) / 2.0
        diagonal = (ref_width ** 2 + ref_height ** 2) ** 0.5

        candidates = []
        for obj in snapshot["objects"]:
            if not self._matches_query(obj, query, frame):
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in obj["box"]]
            except (KeyError, TypeError, ValueError):
                continue
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            distance = ((cx - ref_cx) ** 2 + (cy - ref_cy) ** 2) ** 0.5

            intersection = (
                max(0.0, min(rx2, x2) - max(rx1, x1))
                * max(0.0, min(ry2, y2) - max(ry1, y1))
            )
            area_a = ref_width * ref_height
            area_b = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            union = area_a + area_b - intersection
            overlap = intersection / union if union > 0 else 0.0

            if overlap < 0.02 and distance > max(70.0, diagonal * 0.85):
                continue

            candidate = dict(obj)
            candidate.update({
                "_tracking_id": tracking_id,
                "_tracking_frame": frame,
                "_frame_timestamp": snapshot["timestamp"],
                "source": "yoloe_bytetrack"
            })
            candidates.append((overlap, -distance, candidate))

        if not candidates:
            return None

        candidate = max(candidates, key=lambda item: (item[0], item[1]))[2]
        return candidate if self.start_tracking(candidate) else None

    def find_target(self, query, allow_florence=True, florence_timeout=120.0):
        """
        Acquire a target from one coherent observation.

        YOLOE/ByteTrack is always preferred. Florence-2 is called only when
        the fast detector has no matching target. Every returned detection
        carries the exact image used to produce its bounding box so the
        dedicated tracker can initialize against that same image.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A target description is required.")

        if not self._fast_ready.is_set():
            self._fast_ready.wait(timeout=30.0)
        if self._fast_ready.is_set() and self._fast_error is None:
            self._fast_frame_ready.wait(timeout=5.0)

        snapshot = self.get_fast_snapshot()
        now = time.monotonic()
        fast_matches = []

        if (
            snapshot is not None
            and now - snapshot["timestamp"] <= 3.0
        ):
            frame = snapshot["image"]
            fast_matches = [
                dict(obj)
                for obj in snapshot["objects"]
                if self._matches_query(obj, query, frame)
            ]

        if fast_matches:
            for obj in fast_matches:
                obj["source"] = "yoloe_bytetrack"
                obj["_tracking_frame"] = snapshot["image"]
                obj["_frame_timestamp"] = snapshot["timestamp"]
            print(
                f"[Perception] Fast model found {len(fast_matches)} "
                f"match(es) for '{query}'."
            )
            return fast_matches

        if not allow_florence:
            return []

        # Florence uses a fresh camera frame, and its detections retain that
        # frame for exact tracker initialization after inference completes.
        observation = self.get_observation()
        if observation is None:
            raise RuntimeError("No camera frame is available.")
        frame = observation["image"]
        frame_timestamp = observation["timestamp"]

        print(
            f"[Perception] Fast model found no fresh match for '{query}'; "
            "invoking Florence-2 fallback."
        )
        with self._inference_lock:
            future = self._hybrid.request_florence(frame, query)
            result = future.result(timeout=florence_timeout)

        detections = []
        for detection in result.get("detections", []):
            object_id = self._hybrid.world.register_discovered(detection)
            detections.append({
                **detection,
                "id": object_id,
                "source": "florence2",
                "_tracking_frame": frame,
                "_frame_timestamp": frame_timestamp
            })

        print(
            f"[Perception] Florence fallback returned {len(detections)} "
            "match(es)."
        )
        return detections

    def request_tracking_correction(self, query, box, expansion=2.5):
        """
        Run a non-blocking Florence check in an expanded crop around the
        predicted target. The returned metadata maps crop boxes back to the
        exact full camera frame used for this inference.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A target description is required.")

        observation = self.get_observation()
        if observation is None:
            return None

        frame = observation["image"]
        height, width = frame.shape[:2]
        try:
            x1, y1, x2, y2 = [float(value) for value in box]
        except (TypeError, ValueError):
            return None

        box_width = max(1.0, x2 - x1)
        box_height = max(1.0, y2 - y1)
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        crop_width = max(160.0, box_width * float(expansion))
        crop_height = max(160.0, box_height * float(expansion))

        left = max(0, int(center_x - crop_width / 2.0))
        top = max(0, int(center_y - crop_height / 2.0))
        right = min(width, int(center_x + crop_width / 2.0))
        bottom = min(height, int(center_y + crop_height / 2.0))

        # A crop that covers nearly the whole image provides no speed benefit.
        if (
            (right - left) * (bottom - top)
            >= 0.80 * width * height
        ):
            left, top, right, bottom = 0, 0, width, height

        crop = frame[top:bottom, left:right].copy()
        if crop.size == 0:
            return None

        return {
            "future": self._hybrid.request_florence(crop, query.strip()),
            "frame": frame,
            "timestamp": observation["timestamp"],
            "offset": (left, top),
            "reference_box": [x1, y1, x2, y2],
            "crop_size": (right - left, bottom - top)
        }

    def start_tracking(self, target):
        """Initialize the dedicated optical-flow tracker on the detection frame."""
        object_id = target.get("_tracking_id", target.get("id"))
        if object_id is None:
            return False

        frame = target.get("_tracking_frame")
        frame_timestamp = target.get("_frame_timestamp")
        if frame is None:
            observation = self.get_observation()
            if observation is None:
                return False
            frame = observation["image"]
            frame_timestamp = observation["timestamp"]

        with self._tracking_lock:
            self._flow_tracker.remove_object(object_id)
            started = self._flow_tracker.add_object(
                frame,
                object_id,
                target.get("label", "target"),
                target.get("box", [])
            )
            if started:
                self._tracking_last_timestamp[object_id] = (
                    float(frame_timestamp or time.monotonic())
                )
                self._tracked_cache[object_id] = {
                    key: value for key, value in target.items()
                    if key != "_tracking_frame"
                }
            else:
                self._tracking_last_timestamp.pop(object_id, None)
                self._tracked_cache.pop(object_id, None)
            return started

    def get_tracked_target(self, object_id):
        """Return the latest result produced by the per-frame tracking worker."""
        with self._tracking_lock:
            tracked = self._tracked_cache.get(object_id)
            if tracked is None:
                return None
            return dict(tracked)

    def stop_tracking(self, object_id):
        with self._tracking_lock:
            self._flow_tracker.remove_object(object_id)
            self._tracked_cache.pop(object_id, None)
            self._tracking_last_timestamp.pop(object_id, None)

        with self._tracking_debug_snapshot_lock:
            if self._tracking_debug_snapshot is not None:
                self._tracking_debug_snapshot["objects"] = [
                    item for item in self._tracking_debug_snapshot["objects"]
                    if item.get("id") != object_id
                ]

    def _get_florence(self):
        with self._hybrid.florence_lock:
            if self._hybrid.florence_system is None:
                from perception.system import PerceptionSystem
                print("[Perception] Initializing Florence-2 on demand...")
                self._hybrid.florence_system = PerceptionSystem()
        return self._hybrid.florence_system

    def describe_scene(self):
        observation = self.get_observation()
        if observation is None:
            raise RuntimeError("No camera frame is available.")

        with self._inference_lock:
            perception = self._get_florence()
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

        detections = self.find_target(instruction, allow_florence=True)
        used_florence = any(
            detection.get("source") == "florence2"
            for detection in detections
        )
        described_detections = []
        for detection in detections:
            frame = detection.get("_tracking_frame", observation["image"])
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = detection.get("box", [0, 0, 0, 0])
            box_width = max(0.0, float(x2) - float(x1))
            box_height = max(0.0, float(y2) - float(y1))
            area_ratio = (
                box_width * box_height / float(max(1, width * height))
            )
            if area_ratio >= 0.35:
                proximity = "very large in frame; likely relatively close"
            elif area_ratio >= 0.18:
                proximity = "large in frame; possibly close"
            elif area_ratio >= 0.05:
                proximity = "moderate apparent size"
            else:
                proximity = "small in frame; possibly farther away"
            described_detections.append({
                "label": detection.get("label", "unknown"),
                "confidence": detection.get("confidence", 0.0),
                "box": detection.get("box", []),
                "center": [
                    ((float(x1) + float(x2)) / 2.0) / width,
                    ((float(y1) + float(y2)) / 2.0) / height,
                ],
                "normalized_box": [
                    float(x1) / width,
                    float(y1) / height,
                    float(x2) / width,
                    float(y2) / height,
                ],
                "apparent_size_ratio": round(area_ratio, 4),
                "relative_proximity_hint": proximity,
                "frame_size": {"width": width, "height": height},
                "source": detection.get("source", "yoloe_bytetrack")
            })
        return {
            "instruction": instruction,
            "detections": described_detections,
            "timestamp": observation["timestamp"],
            "model": "Florence-2 fallback" if used_florence else "YOLOE + ByteTrack",
            "distance_note": (
                "Apparent size is only a rough relative-proximity cue. "
                "It is not metric depth or a measured physical distance."
            )
        }

    def stop(self):
        if not self._running and not self._connected:
            self._stop_event.set()
            for thread in (self._tracking_thread, self._debug_thread):
                if thread is not None:
                    thread.join(timeout=5.0)
            self._hybrid.close()
            return

        self._stop_event.set()

        for thread in (
            self._capture_thread,
            self._fast_thread,
            self._tracking_thread,
            self._debug_thread
        ):
            if thread is not None:
                thread.join(timeout=5.0)

        self.camera.disconnect()
        self._running = False
        self._connected = False
        self._hybrid.close()

        print("[Perception] Runtime stopped.")
