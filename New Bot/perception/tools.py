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


def register_perception_tools(registry, runtime):
    tracking = VisualTrackingTools(runtime)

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
