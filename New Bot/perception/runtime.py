import os
import threading
import time

import cv2
import numpy as np

from perception.camera import Camera
from perception.hybrid import HybridPerception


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
    """Live camera and continuous text-prompted YOLOE + ByteTrack perception."""

    def __init__(self, camera_source):
        self.camera = Camera(source=camera_source)

        self._frame = None
        self._frame_timestamp = 0.0
        self._frame_lock = threading.Lock()
        self._fast_snapshot_lock = threading.Lock()
        self._fast_snapshot = None

        self._tracking_lock = threading.Lock()
        self._tracking_sessions = {}
        self._stop_event = threading.Event()
        self._capture_thread = None
        self._fast_thread = None
        self._debug_thread = None
        self._debug_enabled = os.environ.get(
            "ROBOT_SHOW_DETECTION_WINDOW", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}

        self._connected = False
        self._running = False
        self._error = None

        self._hybrid = HybridPerception()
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
        print("[Perception] Text-prompted YOLOE segmentation + ByteTrack loading in background.")
        print("[Perception] YOLOE + ByteTrack is the sole object detection and tracking system.")

    def _capture_loop(self):
        """Capture frames and recover the stream without treating stale frames as live."""
        retry_delay = 1.0
        while not self._stop_event.is_set():
            try:
                observation = self.camera.read()
                if observation is None or observation.image is None:
                    self._connected = False
                    self._error = self.camera.last_error or "Camera returned no frame."
                    self.camera.disconnect()
                    if self._stop_event.wait(retry_delay):
                        break
                    try:
                        self.camera.connect()
                        self._connected = True
                        self._error = None
                        retry_delay = 1.0
                    except Exception as reconnect_error:
                        self._error = str(reconnect_error)
                        print(f"[Perception] Camera reconnect failed: {reconnect_error}")
                        retry_delay = min(15.0, retry_delay * 2.0)
                    continue

                with self._frame_lock:
                    self._frame = observation.image
                    self._frame_timestamp = observation.timestamp
                self._connected = True
                self._error = None
                retry_delay = 1.0

            except Exception as error:
                self._connected = False
                self._error = str(error)
                print(f"[Perception] Camera error: {error}")
                self.camera.disconnect()
                if self._stop_event.wait(retry_delay):
                    break
                try:
                    self.camera.connect()
                    self._connected = True
                    self._error = None
                    retry_delay = 1.0
                except Exception as reconnect_error:
                    self._error = str(reconnect_error)
                    print(f"[Perception] Camera reconnect failed: {reconnect_error}")
                    retry_delay = min(15.0, retry_delay * 2.0)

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
                # Keep detections and their source frame together so every
                # bounding-box measurement is tied to the exact image analyzed.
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
        """Display the latest YOLOE detections on their exact source frame."""
        window = "Robot Vision - YOLOE + ByteTrack"
        try:
            while not self._stop_event.is_set():
                snapshot = self.get_fast_snapshot()
                if snapshot is not None:
                    display = snapshot["image"]
                    height, width = display.shape[:2]
                    for obj in snapshot["objects"]:
                        box = obj.get("box")
                        if not box or len(box) != 4:
                            continue
                        x1, y1, x2, y2 = [int(value) for value in box]
                        label = str(obj.get("label", "object"))
                        confidence = float(obj.get("confidence", 0.0))
                        track_id = obj.get("id", -1)
                        color = (0, 220, 0)
                        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            display,
                            f"{label} #{track_id} {confidence:.2f}",
                            (x1, max(18, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2,
                            cv2.LINE_AA
                        )
                    age = max(0.0, time.monotonic() - snapshot["timestamp"])
                    status = (
                        f"YOLOE + ByteTrack: {len(snapshot['objects'])} objects | "
                        f"Frame age: {age:.2f}s"
                    )
                    cv2.rectangle(display, (0, 0), (width, 30), (25, 25, 25), -1)
                    cv2.putText(
                        display, status, (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1, cv2.LINE_AA
                    )
                    cv2.imshow(window, display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[Perception] YOLOE debug window closed by user.")
                    break
                time.sleep(0.01)
        except Exception as error:
            print(f"[Perception] Bounding-box debug window unavailable: {error}")
        finally:
            try:
                cv2.destroyWindow(window)
            except Exception:
                pass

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
            has_frame = self._frame is not None
            age = None
            if self._frame_timestamp:
                age = max(0.0, time.monotonic() - self._frame_timestamp)

        # Transport-open is not equivalent to a live camera. A stream that has
        # stopped producing frames is reported disconnected/stale to consumers.
        frame_fresh = age is not None and age <= 1.5
        transport_connected = self._connected and self.camera.is_connected()
        connected = bool(transport_connected and frame_fresh)
        return {
            "connected": connected,
            "transport_connected": transport_connected,
            "frame_fresh": frame_fresh,
            "running": self._running,
            "has_frame": has_frame,
            "frame_age_seconds": age,
            "error": self._error or self.camera.last_error,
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
            "active_tracking_sessions": len(self._tracking_sessions)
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

        label_words = set(label.replace("-", " ").replace("_", " ").split())
        aliases = {
            "stair": {"stair", "stairs", "staircase", "stairway", "steps"},
            "stairs": {"stair", "stairs", "staircase", "stairway", "steps"},
            "staircase": {"stair", "stairs", "staircase", "stairway", "steps"},
            "stairway": {"stair", "stairs", "staircase", "stairway", "steps"},
            "step": {"stair", "stairs", "staircase", "stairway", "steps"},
            "piano": {"piano"},
            "sofa": {"sofa", "couch", "loveseat"},
            "couch": {"sofa", "couch", "loveseat"},
            "tv": {"television"},
            "television": {"television"},
        }
        if nouns and not any(
            word == label
            or bool(aliases.get(word, {word}) & label_words)
            or (
                len(word) > 3
                and word.endswith("s")
                and word[:-1] in label_words
            )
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

    def find_target(self, query):
        """Find matching objects in the latest YOLOE + ByteTrack snapshot."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A target description is required.")

        if not self._fast_ready.is_set() and not self._fast_ready.wait(timeout=30.0):
            return []
        if self._fast_error is not None:
            return []
        if not self._fast_frame_ready.wait(timeout=5.0):
            return []

        snapshot = self.get_fast_snapshot()
        if snapshot is None or time.monotonic() - snapshot["timestamp"] > 1.5:
            return []

        matches = [
            dict(obj)
            for obj in snapshot["objects"]
            if self._matches_query(obj, query, snapshot["image"])
        ]
        for obj in matches:
            obj["source"] = "yoloe_bytetrack"
            obj["_tracking_frame"] = snapshot["image"]
            obj["_frame_timestamp"] = snapshot["timestamp"]
        if matches:
            print(
                f"[Perception] YOLOE + ByteTrack found {len(matches)} "
                f"match(es) for '{query}'."
            )
        return matches

    @staticmethod
    def _box_iou(first, second):
        ax1, ay1, ax2, ay2 = [float(value) for value in first]
        bx1, by1, bx2, by2 = [float(value) for value in second]
        intersection = (
            max(0.0, min(ax2, bx2) - max(ax1, bx1))
            * max(0.0, min(ay2, by2) - max(ay1, by1))
        )
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def start_tracking(self, target):
        """Create a logical tracking session backed directly by ByteTrack IDs."""
        tracking_id = target.get("_tracking_id", target.get("id"))
        detector_id = target.get("id")
        box = target.get("box")
        if tracking_id is None or detector_id is None or not box:
            return False

        query = str(target.get("_tracking_query") or target.get("label", "")).strip()
        with self._tracking_lock:
            self._tracking_sessions[tracking_id] = {
                "query": query,
                "label": target.get("label", query or "target"),
                "detector_id": detector_id,
                "box": list(box),
                "last_timestamp": float(target.get("_frame_timestamp") or 0.0),
            }
        return True

    def get_tracked_target(self, tracking_id):
        """Return the newest YOLOE detection associated with this target session."""
        snapshot = self.get_fast_snapshot()
        if snapshot is None or time.monotonic() - snapshot["timestamp"] > 1.5:
            return None

        with self._tracking_lock:
            session = self._tracking_sessions.get(tracking_id)
            if session is None:
                return None
            session = dict(session)

        frame = snapshot["image"]
        objects = [
            obj for obj in snapshot["objects"]
            if self._matches_query(obj, session["query"], frame)
        ]
        if not objects:
            return None

        selected = next(
            (obj for obj in objects if obj.get("id") == session["detector_id"]),
            None
        )
        if selected is None:
            rx1, ry1, rx2, ry2 = [float(value) for value in session["box"]]
            ref_width = max(1.0, rx2 - rx1)
            ref_height = max(1.0, ry2 - ry1)
            ref_cx, ref_cy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
            diagonal = (ref_width ** 2 + ref_height ** 2) ** 0.5
            ranked = []
            for candidate in objects:
                box = candidate.get("box")
                if not box or len(box) != 4:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box]
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                distance = ((cx - ref_cx) ** 2 + (cy - ref_cy) ** 2) ** 0.5
                overlap = self._box_iou(session["box"], box)
                if overlap < 0.02 and distance > max(70.0, diagonal * 0.85):
                    continue
                ranked.append((overlap, -distance, candidate))
            if not ranked:
                return None
            selected = max(ranked, key=lambda item: (item[0], item[1]))[2]

        result = dict(selected)
        result.update({
            "source": "yoloe_bytetrack",
            "_tracking_frame": frame,
            "_frame_timestamp": snapshot["timestamp"],
            "tracking": True,
        })
        with self._tracking_lock:
            current = self._tracking_sessions.get(tracking_id)
            if current is not None:
                current["detector_id"] = selected.get("id")
                current["box"] = list(selected.get("box", current["box"]))
                current["last_timestamp"] = snapshot["timestamp"]
        return result

    def stop_tracking(self, tracking_id):
        with self._tracking_lock:
            return self._tracking_sessions.pop(tracking_id, None) is not None

    def describe_scene(self):
        """Summarize currently detected objects without invoking another model."""
        snapshot = self.get_fast_snapshot()
        if snapshot is None or time.monotonic() - snapshot["timestamp"] > 1.5:
            raise RuntimeError("No fresh YOLOE observation is available.")

        counts = {}
        for obj in snapshot["objects"]:
            label = str(obj.get("label", "object"))
            counts[label] = counts.get(label, 0) + 1
        if counts:
            summary = ", ".join(
                f"{count} {label}{'s' if count != 1 else ''}"
                for label, count in sorted(counts.items())
            )
            caption = f"YOLOE currently detects: {summary}."
        else:
            caption = "YOLOE currently detects no recognized objects."
        # Tool results must be plain JSON data. Do not expose NumPy masks,
        # source frames, or other internal detector payloads to the registry.
        serializable_objects = []
        for obj in snapshot["objects"]:
            box = obj.get("box", [])
            serializable_objects.append({
                "label": str(obj.get("label", "object")),
                "confidence": float(obj.get("confidence", 0.0)),
                "box": [float(value) for value in box],
                "track_id": (
                    int(obj["id"])
                    if isinstance(obj.get("id"), (int, np.integer))
                    else None
                ),
                "source": "yoloe_bytetrack",
            })
        return {
            "caption": caption,
            "objects": serializable_objects,
            "timestamp": float(snapshot["timestamp"]),
            "model": "YOLOE + ByteTrack",
        }

    def inspect_visual_input(self, instruction=None, target=None):
        # Local models sometimes emit "target" even though older schemas used
        # "instruction". Accept either spelling at the runtime boundary.
        instruction = instruction if instruction is not None else target
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A visual instruction or target is required.")

        snapshot = self.get_fast_snapshot()
        if snapshot is None or time.monotonic() - snapshot["timestamp"] > 1.5:
            raise RuntimeError("No fresh YOLOE observation is available.")

        frame = snapshot["image"]
        height, width = frame.shape[:2]
        detections = [
            obj for obj in snapshot["objects"]
            if self._matches_query(obj, instruction, frame)
        ]
        described = []
        for detection in detections:
            x1, y1, x2, y2 = detection.get("box", [0, 0, 0, 0])
            area_ratio = (
                max(0.0, float(x2) - float(x1))
                * max(0.0, float(y2) - float(y1))
                / float(max(1, width * height))
            )
            if area_ratio >= 0.35:
                proximity = "very large in frame; likely relatively close"
            elif area_ratio >= 0.18:
                proximity = "large in frame; possibly close"
            elif area_ratio >= 0.05:
                proximity = "moderate apparent size"
            else:
                proximity = "small in frame; possibly farther away"
            described.append({
                "label": detection.get("label", "unknown"),
                "confidence": detection.get("confidence", 0.0),
                "box": detection.get("box", []),
                "track_id": detection.get("id"),
                "center": [
                    ((float(x1) + float(x2)) / 2.0) / width,
                    ((float(y1) + float(y2)) / 2.0) / height,
                ],
                "normalized_box": [
                    float(x1) / width, float(y1) / height,
                    float(x2) / width, float(y2) / height,
                ],
                "apparent_size_ratio": round(area_ratio, 4),
                "relative_proximity_hint": proximity,
                "frame_size": {"width": width, "height": height},
                "source": "yoloe_bytetrack",
            })
        return {
            "instruction": instruction,
            "detections": described,
            "timestamp": snapshot["timestamp"],
            "model": "YOLOE + ByteTrack",
            "distance_note": (
                "Apparent size is only a rough relative-proximity cue. "
                "It is not metric depth or a measured physical distance."
            ),
        }

    def stop(self):
        if not self._running and not self._connected:
            self._stop_event.set()
            for thread in (self._capture_thread, self._fast_thread, self._debug_thread):
                if thread is not None:
                    thread.join(timeout=5.0)
            self._hybrid.close()
            return

        self._stop_event.set()

        for thread in (
            self._capture_thread,
            self._fast_thread,
            self._debug_thread
        ):
            if thread is not None:
                thread.join(timeout=5.0)

        self.camera.disconnect()
        self._running = False
        self._connected = False
        self._hybrid.close()

        print("[Perception] Runtime stopped.")
