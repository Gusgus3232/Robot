import threading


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
    area_ratio = (box_width * box_height) / float(max(1, width * height))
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
            float(x1) / width,
            float(y1) / height,
            float(x2) / width,
            float(y2) / height,
        ],
        "apparent_size_ratio": round(area_ratio, 4),
        "relative_proximity_hint": proximity,
    }


class VisualTrackingTools:
    """Expose the existing optical-flow tracker as agent-selectable tools."""

    def __init__(self, runtime):
        self.runtime = runtime
        self._lock = threading.Lock()
        self._sessions = {}
        self._next_id = 1

    def start(self, target):
        target = str(target).strip()
        if not target:
            return {"success": False, "message": "A target description is required."}

        detections = self.runtime.find_target(target, allow_florence=True)
        if not detections:
            return {
                "success": False,
                "visible": False,
                "target": target,
                "message": "No matching target was found.",
            }

        selected = max(
            detections,
            key=lambda item: (
                item.get("source") == "rtdetr_bytetrack",
                float(item.get("confidence", 0.0)),
            ),
        )
        with self._lock:
            tracking_id = f"agent-track-{self._next_id}"
            self._next_id += 1

        selected["_tracking_id"] = tracking_id
        if not self.runtime.start_tracking(selected):
            return {
                "success": False,
                "target": target,
                "message": "The target was detected, but optical-flow tracking could not be initialized.",
                "detection": {
                    "label": selected.get("label", target),
                    "box": selected.get("box"),
                    "source": selected.get("source"),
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
            "source": selected.get("source"),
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
                "message": "The tracker currently cannot see the target. Use its last known position to choose a search strategy or reacquire it.",
            }

        observation = self.runtime.get_observation()
        frame = observation["image"] if observation else None
        metrics = _visual_metrics(tracked, frame)
        with self._lock:
            current = self._sessions.get(tracking_id)
            if current is not None:
                current["last_observation"] = metrics
        return {
            "success": True,
            "tracking_id": tracking_id,
            "target": tracked.get("label", session["label"]),
            "source": tracked.get("source", "optical_flow"),
            "visible": True,
            **metrics,
        }

    def stop(self, tracking_id):
        with self._lock:
            existed = self._sessions.pop(tracking_id, None) is not None
        self.runtime.stop_tracking(tracking_id)
        return {
            "success": True,
            "tracking_id": tracking_id,
            "stopped": existed,
        }

    def stop_all(self):
        with self._lock:
            tracking_ids = list(self._sessions)
            self._sessions.clear()
        for tracking_id in tracking_ids:
            self.runtime.stop_tracking(tracking_id)
        return {"success": True, "stopped_sessions": len(tracking_ids)}


def register_perception_tools(registry, runtime):
    tracking = VisualTrackingTools(runtime)

    registry.register(
        name="get_camera_status",
        description=(
            "Inspect the current camera and observation pipeline status. "
            "Use when camera availability or sensor health matters."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        handler=runtime.get_status
    )

    registry.register(
        name="describe_scene",
        description=(
            "Analyze a current camera frame and return a detailed natural-language "
            "scene description. Use to understand surroundings, inspect context, "
            "or plan a search when a target is not currently detected."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        handler=runtime.describe_scene
    )

    registry.register(
        name="inspect_visual_input",
        description=(
            "Search the current camera image for visual content matching a "
            "natural-language instruction. Returns labels, bounding boxes, "
            "normalized target centers, apparent frame-area ratios, and a rough "
            "relative-proximity hint. This is visual size information, not metric "
            "depth or a measured distance."
        ),
        parameters={
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "What visual content to look for."
                }
            },
            "required": ["instruction"]
        },
        handler=runtime.inspect_visual_input
    )

    registry.register(
        name="start_object_tracking",
        description=(
            "Find a named target using the fast detector first and Florence-2 "
            "when needed, then initialize the existing optical-flow tracker. "
            "Returns a tracking_id and the target's normalized image position "
            "and apparent size. This starts tracking only; it does not move."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Description of the object to detect and track."
                }
            },
            "required": ["target"]
        },
        handler=tracking.start
    )

    registry.register(
        name="get_object_tracking",
        description=(
            "Get one current optical-flow tracking observation for a tracking_id. "
            "Returns visibility, normalized image position, apparent size, and "
            "a rough relative-proximity hint. The tracker updates continuously, "
            "so do not poll this tool repeatedly in a tight loop. After receiving "
            "a result, decide whether to move, hold, search, or reacquire."
        ),
        parameters={
            "type": "object",
            "properties": {
                "tracking_id": {
                    "type": "string",
                    "description": "ID returned by start_object_tracking."
                }
            },
            "required": ["tracking_id"]
        },
        handler=tracking.get
    )

    registry.register(
        name="stop_object_tracking",
        description="Release an optical-flow tracking session when it is no longer needed.",
        parameters={
            "type": "object",
            "properties": {
                "tracking_id": {
                    "type": "string",
                    "description": "ID returned by start_object_tracking."
                }
            },
            "required": ["tracking_id"]
        },
        handler=tracking.stop
    )

    registry.register(
        name="stop_all_object_tracking",
        description="Stop and release all agent-created optical-flow tracking sessions.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=tracking.stop_all
    )
