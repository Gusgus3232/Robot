import threading

from robot.core.capabilities import (
    CapabilityAvailability,
    CapabilityDescriptor,
    CapabilityFeedback,
    CapabilityInput,
    CapabilityOutput,
)


def _visual_metrics(detection, fallback_frame=None):
    frame = detection.get("_tracking_frame")
    if frame is None:
        frame = fallback_frame
    if frame is None:
        return {
            "center": None,
            "normalized_box": None,
            "apparent_size_ratio": None,
            "relative_proximity_hint": "unknown",
        }

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = detection.get("box", [0, 0, 0, 0])
    box_width = max(0.0, float(x2) - float(x1))
    box_height = max(0.0, float(y2) - float(y1))
    area_ratio = box_width * box_height / float(max(1, width * height))
    if area_ratio >= 0.35:
        proximity = "very large in frame; likely relatively close"
    elif area_ratio >= 0.18:
        proximity = "large in frame; possibly close"
    elif area_ratio >= 0.05:
        proximity = "moderate apparent size"
    else:
        proximity = "small in frame; possibly farther away"

    return {
        "frame_size": {"width": width, "height": height},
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
    }


class VisualTrackingTools:
    """Expose ByteTrack-backed object tracking sessions to the AI planner."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._lock = threading.Lock()
        self._sessions = {}
        self._next_id = 1

    def start(self, target):
        target = str(target).strip()
        if not target:
            return {"success": False, "message": "A target description is required."}

        detections = self.runtime.find_target(target)
        if not detections:
            snapshot = self.runtime.get_fast_snapshot()
            labels = sorted({
                str(obj.get("label", "object"))
                for obj in (snapshot["objects"] if snapshot else [])
            })
            return {
                "success": False,
                "visible": False,
                "target": target,
                "available_labels": labels,
                "message": (
                    "YOLOE did not detect a matching target in the latest frame. "
                    "Currently detected labels: "
                    + (", ".join(labels) if labels else "none")
                    + ". Try one of these labels or explain that the target is not recognized."
                ),
            }

        selected = max(
            detections,
            key=lambda item: (
                float(item.get("confidence", 0.0)),
                (item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1]),
            ),
        )
        with self._lock:
            tracking_id = f"agent-track-{self._next_id}"
            self._next_id += 1

        selected["_tracking_id"] = tracking_id
        selected["_tracking_query"] = target
        if not self.runtime.start_tracking(selected):
            return {
                "success": False,
                "target": target,
                "message": "YOLOE detected the target but did not provide a valid ByteTrack ID.",
                "detection": {
                    "label": selected.get("label", target),
                    "box": selected.get("box"),
                    "source": "yoloe_bytetrack",
                    **_visual_metrics(selected),
                },
            }

        metrics = _visual_metrics(selected)
        with self._lock:
            self._sessions[tracking_id] = {
                "target": target,
                "label": selected.get("label", target),
                "last_observation": metrics,
            }
        return {
            "success": True,
            "tracking_id": tracking_id,
            "target": selected.get("label", target),
            "source": "yoloe_bytetrack",
            "detector_track_id": selected.get("id"),
            "visible": True,
            **metrics,
        }

    def get(self, tracking_id):
        with self._lock:
            session = self._sessions.get(tracking_id)
        if session is None:
            return {
                "success": False,
                "tracking_id": tracking_id,
                "message": "Unknown or expired tracking session.",
            }

        tracked = self.runtime.get_tracked_target(tracking_id)
        if tracked is None:
            return {
                "success": True,
                "tracking_id": tracking_id,
                "target": session["target"],
                "visible": False,
                "last_known_observation": session.get("last_observation"),
                "message": (
                    "YOLOE has no fresh matching detection for this target. "
                    "Use its last known position to decide whether to search or reacquire."
                ),
            }

        metrics = _visual_metrics(tracked)
        with self._lock:
            current = self._sessions.get(tracking_id)
            if current is not None:
                current["last_observation"] = metrics
        return {
            "success": True,
            "tracking_id": tracking_id,
            "target": tracked.get("label", session["label"]),
            "source": "yoloe_bytetrack",
            "detector_track_id": tracked.get("id"),
            "visible": True,
            **metrics,
        }

    def stop(self, tracking_id):
        with self._lock:
            existed = self._sessions.pop(tracking_id, None) is not None
        self.runtime.stop_tracking(tracking_id)
        return {"success": True, "tracking_id": tracking_id, "stopped": existed}

    def stop_all(self):
        with self._lock:
            tracking_ids = list(self._sessions)
            self._sessions.clear()
        for tracking_id in tracking_ids:
            self.runtime.stop_tracking(tracking_id)
        return {"success": True, "stopped_sessions": len(tracking_ids)}


def _visual_capability_availability(runtime):
    try:
        status = runtime.get_status()
    except Exception as error:
        return CapabilityAvailability(
            "unknown",
            f"Perception status could not be read: {type(error).__name__}: {error}",
        )

    if status.get("connected") is False:
        return CapabilityAvailability(
            "unavailable", "The camera reports disconnected."
        )
    if status.get("connected") is not True:
        return CapabilityAvailability(
            "unknown", "The camera connection state is unavailable."
        )
    if status.get("running") is not True:
        return CapabilityAvailability(
            "unavailable", "The camera/perception runtime is not running."
        )
    if status.get("fast_model_ready") is not True:
        detail = status.get("fast_model_error") or "YOLOE is not ready."
        return CapabilityAvailability("unavailable", str(detail))

    frame_age = status.get("frame_age_seconds")
    detection_age = status.get("fast_detection_age_seconds")
    if frame_age is None or frame_age > 1.5:
        return CapabilityAvailability(
            "unavailable", "The latest camera frame is missing or stale."
        )
    if detection_age is None or detection_age > 1.0:
        return CapabilityAvailability(
            "unavailable", "The latest YOLOE detection result is missing or stale."
        )
    return CapabilityAvailability("available")


def _register_visual_capabilities(capability_registry, runtime):
    if capability_registry is None:
        return

    availability = lambda: _visual_capability_availability(runtime)
    detection_feedback = CapabilityFeedback(
        name="object_detections",
        description=(
            "YOLOE object detections with labels, confidence, image-space boxes, "
            "and available ByteTrack identities."
        ),
        evidence_kind="sensor_observation",
        supports=(
            "Reports objects the current detector recognizes in a recent camera frame.",
            "Provides image-space location and apparent image area.",
        ),
        limitations=(
            "Objects may be missed, misclassified, occluded, or assigned uncertain confidence.",
            "Image-space boxes and apparent area do not provide metric distance or physical dimensions.",
            "A detection does not establish that an object is reachable or safe to interact with.",
        ),
    )
    frame_feedback = CapabilityFeedback(
        name="camera_frame_freshness",
        description="Camera runtime and frame-age metadata.",
        evidence_kind="controller_state",
        supports=("Reports whether the runtime is active and how old the latest frame is.",),
        limitations=(
            "Freshness does not guarantee that the image is correctly exposed, calibrated, or semantically understood.",
        ),
    )

    capability_registry.register(
        CapabilityDescriptor(
            identifier="vision.query_objects",
            name="Query visible objects",
            kind="sensor",
            interaction_mode="query",
            domain="vision",
            description=(
                "Use the active camera and YOLOE detector to find objects matching "
                "a supplied category or visual description."
            ),
            inputs=(
                CapabilityInput(
                    name="instruction",
                    value_type="string",
                    description="Object category or visual description to query in the current frame.",
                ),
            ),
            outputs=(
                CapabilityOutput("instruction", "string", "The visual query that was evaluated."),
                CapabilityOutput(
                    "detections", "array", "Matching detections from the latest YOLOE frame.",
                    item_type="object",
                    properties=(
                        CapabilityOutput("label", "string", "Detected object category."),
                        CapabilityOutput("confidence", "number", "Detector confidence score."),
                        CapabilityOutput("box", "array", "Pixel-space bounding box [x1, y1, x2, y2].", unit="pixels", item_type="number"),
                        CapabilityOutput("track_id", "integer", "ByteTrack identity when available.", nullable=True),
                        CapabilityOutput("center", "array", "Normalized image center [x, y] in the range 0..1.", unit="normalized_image_coordinates", item_type="number"),
                        CapabilityOutput("normalized_box", "array", "Normalized image bounding box [x1, y1, x2, y2].", unit="normalized_image_coordinates", item_type="number"),
                        CapabilityOutput("apparent_size_ratio", "number", "Bounding-box area divided by frame area."),
                        CapabilityOutput("relative_proximity_hint", "string", "Qualitative image-size heuristic, not metric depth."),
                        CapabilityOutput(
                            "frame_size", "object", "Source image dimensions.",
                            properties=(
                                CapabilityOutput("width", "integer", "Frame width in pixels.", unit="pixels"),
                                CapabilityOutput("height", "integer", "Frame height in pixels.", unit="pixels"),
                            ),
                        ),
                        CapabilityOutput("source", "string", "Detection/tracking source identifier."),
                    ),
                ),
                CapabilityOutput("timestamp", "number", "Monotonic timestamp of the analyzed detector snapshot.", unit="seconds"),
                CapabilityOutput("model", "string", "Perception model/pipeline identifier."),
                CapabilityOutput("distance_note", "string", "Limitation statement about apparent size and distance."),
            ),
            preconditions=(
                "The camera/perception runtime is running.",
                "The YOLOE detector is ready and has produced a fresh result.",
            ),
            constraints=(
                "Recognition is limited to categories and visual concepts supported by the configured detector.",
                "Color filtering, when used, is an approximate image-pixel test within detected regions.",
                "Returned coordinates are normalized image coordinates or image-space boxes, not world coordinates.",
            ),
            possible_effects=(
                "Produces a detector-backed observation of matching visible objects.",
                "May return no detections when the object is absent, occluded, outside the frame, or not recognized.",
            ),
            feedback=(detection_feedback,),
            implementation_ref="PerceptionRuntime.inspect_visual_input",
        ),
        availability_provider=availability,
    )

    capability_registry.register(
        CapabilityDescriptor(
            identifier="state_feedback.camera_runtime",
            name="Read camera and detector status",
            kind="state_feedback",
            interaction_mode="query",
            domain="vision",
            description=(
                "Read camera connection/runtime health, YOLOE readiness, frame "
                "and detection freshness, inference timing, and active tracking count."
            ),
            inputs=(),
            outputs=(
                CapabilityOutput("connected", "boolean", "Whether the camera transport is connected and a fresh frame is arriving."),
                CapabilityOutput("transport_connected", "boolean", "Whether the underlying camera transport is open, independent of frame freshness."),
                CapabilityOutput("frame_fresh", "boolean", "Whether the latest captured frame is within the runtime freshness threshold."),
                CapabilityOutput("running", "boolean", "Whether the perception runtime is running."),
                CapabilityOutput("has_frame", "boolean", "Whether a camera frame is currently available."),
                CapabilityOutput("frame_age_seconds", "number", "Age of the latest camera frame.", unit="seconds", nullable=True),
                CapabilityOutput("error", "string", "Camera/runtime error, if any.", nullable=True),
                CapabilityOutput("fast_model_loaded", "boolean", "Whether the YOLOE model object is loaded."),
                CapabilityOutput("fast_model_name", "string", "YOLOE model identifier.", nullable=True),
                CapabilityOutput("fast_device", "string", "Inference device identifier.", nullable=True),
                CapabilityOutput("fast_backend", "string", "Inference backend identifier.", nullable=True),
                CapabilityOutput("fast_model_ready", "boolean", "Whether model and first-frame readiness gates passed."),
                CapabilityOutput("fast_model_error", "string", "YOLOE initialization/inference error, if any.", nullable=True),
                CapabilityOutput("fast_detection_age_seconds", "number", "Age of the latest YOLOE detection result.", unit="seconds", nullable=True),
                CapabilityOutput("fast_inference_seconds", "number", "Most recent inference duration.", unit="seconds", nullable=True),
                CapabilityOutput("fast_inference_fps", "number", "Recent detector throughput.", unit="frames_per_second", nullable=True),
                CapabilityOutput("fast_objects", "integer", "Number of objects in the latest detector snapshot."),
                CapabilityOutput("active_tracking_sessions", "integer", "Number of active ByteTrack sessions."),
            ),
            preconditions=(
                "The PerceptionRuntime object has been initialized.",
            ),
            constraints=(
                "Status retrieval does not itself capture a new frame or run a new detector inference.",
                "A running runtime or ready model does not guarantee that any particular object will be recognized.",
            ),
            possible_effects=(
                "Produces a point-in-time health and freshness report without intentionally changing the physical environment.",
            ),
            feedback=(
                frame_feedback,
                CapabilityFeedback(
                    name="detector_readiness",
                    description="YOLOE model readiness and inference status.",
                    evidence_kind="controller_state",
                    supports=("Reports model readiness, most recent inference timing, and detector freshness.",),
                    limitations=(
                        "Readiness and throughput do not establish detection accuracy or object identity correctness.",
                    ),
                ),
            ),
            implementation_ref="PerceptionRuntime.get_status",
        ),
        availability=CapabilityAvailability("available"),
    )

    capability_registry.register(
        CapabilityDescriptor(
            identifier="vision.inventory_scene",
            name="Inventory visible scene objects",
            kind="sensor",
            interaction_mode="query",
            domain="vision",
            description=(
                "Read the labels and counts of objects detected in the current "
                "camera scene using the configured YOLOE vocabulary."
            ),
            inputs=(),
            outputs=(
                CapabilityOutput("caption", "string", "Detector-backed natural-language inventory summary."),
                CapabilityOutput(
                    "objects", "array", "All recognized objects in the current detector snapshot.",
                    item_type="object",
                    properties=(
                        CapabilityOutput("label", "string", "Detected object category."),
                        CapabilityOutput("confidence", "number", "Detector confidence score."),
                        CapabilityOutput("box", "array", "Pixel-space bounding box [x1, y1, x2, y2].", unit="pixels", item_type="number"),
                        CapabilityOutput("track_id", "integer", "ByteTrack identity when available.", nullable=True),
                        CapabilityOutput("source", "string", "Detection/tracking source identifier."),
                    ),
                ),
                CapabilityOutput("timestamp", "number", "Monotonic timestamp of the analyzed detector snapshot.", unit="seconds"),
                CapabilityOutput("model", "string", "Perception model/pipeline identifier."),
            ),
            preconditions=(
                "The camera/perception runtime is running.",
                "The YOLOE detector is ready and has produced a fresh result.",
            ),
            constraints=(
                "This is a detector-backed object inventory, not a natural-language scene caption.",
                "Only categories represented by the configured detector vocabulary can be reported.",
            ),
            possible_effects=(
                "Produces a summary of currently detected object categories and counts.",
            ),
            feedback=(detection_feedback,),
            implementation_ref="PerceptionRuntime.describe_scene",
        ),
        availability_provider=availability,
    )


def register_perception_tools(registry, runtime, capability_registry=None):
    tracking = VisualTrackingTools(runtime)
    _register_visual_capabilities(capability_registry, runtime)

    registry.register(
        name="get_camera_status",
        description=(
            "Inspect camera health, YOLOE model readiness, detection freshness, "
            "and the number of visible objects."
        ),
        parameters={"type": "object", "properties": {}, "required": []},
        handler=runtime.get_status,
    )

    registry.register(
        name="describe_scene",
        description=(
            "Summarize the objects YOLOE currently detects using its configured text-prompt vocabulary and labels. "
            "This is a detector-backed inventory, not a generated natural-language caption."
        ),
        parameters={"type": "object", "properties": {}, "required": []},
        handler=runtime.describe_scene,
    )

    registry.register(
        name="inspect_visual_input",
        description=(
            "Search the latest YOLOE frame for objects matching a natural-language "
            "description. Supports object names and color filters, including combined "
            "queries such as 'yellow ball' and color-only queries such as 'yellow objects'. "
            "Color is checked from HSV pixels inside each detected object's box or mask; "
            "it is not a semantic color label from YOLOE. Returns labels, confidence, "
            "bounding boxes, ByteTrack IDs, normalized centers, apparent image-area ratios, "
            "and rough relative proximity. Recognition still requires YOLOE to detect the "
            "object category first, and color filtering is an approximate image-color test."
        ),
        parameters={
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "The object or visible category to look for."
                },
                "target": {
                    "type": "string",
                    "description": "Alias for instruction: the object or visible category to look for."
                }
            },
            "required": [],
        },
        handler=runtime.inspect_visual_input,
    )

    registry.register(
        name="start_object_tracking",
        description=(
            "Find a currently visible target using YOLOE and create a logical tracking "
            "session backed directly by its ByteTrack identity. Returns a tracking_id, "
            "normalized image position, apparent size, and detector track ID. "
            "This starts tracking only; it does not move."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Description of the object to detect and track."
                }
            },
            "required": ["target"],
        },
        handler=tracking.start,
    )

    registry.register(
        name="get_object_tracking",
        description=(
            "Get the latest YOLOE + ByteTrack observation for a tracking_id. "
            "Returns visibility, normalized position, apparent size, and relative "
            "proximity. If no fresh detection is associated with the target, visibility "
            "is false and the last known observation is returned."
        ),
        parameters={
            "type": "object",
            "properties": {
                "tracking_id": {
                    "type": "string",
                    "description": "ID returned by start_object_tracking."
                }
            },
            "required": ["tracking_id"],
        },
        handler=tracking.get,
    )

    registry.register(
        name="stop_object_tracking",
        description="Release a YOLOE + ByteTrack tracking session.",
        parameters={
            "type": "object",
            "properties": {
                "tracking_id": {
                    "type": "string",
                    "description": "ID returned by start_object_tracking."
                }
            },
            "required": ["tracking_id"],
        },
        handler=tracking.stop,
    )

    registry.register(
        name="stop_all_object_tracking",
        description="Release all agent-created YOLOE + ByteTrack tracking sessions.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=tracking.stop_all,
    )
