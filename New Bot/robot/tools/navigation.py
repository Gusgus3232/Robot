import threading
import time
import traceback

from perception.spatial import box_iou


OBSERVATION_DELAY = 0.08
TARGET_LOST_GRACE = 1.0
TARGET_LOSS_MOTION_GRACE = 0.25
FLORENCE_RETRY_INTERVAL = 5.0
FLORENCE_RECHECK_INTERVAL = 3.0
MAX_LINEAR_SPEED = 1.0
MAX_ANGULAR_SPEED = 0.25
STEERING_GAIN = 0.9
STEERING_SMOOTHING = 0.35
STEERING_DEADBAND = 0.04


class NavigationController:
    """Visual approach/follow using hybrid perception and the shared motion API."""

    def __init__(
        self,
        perception,
        movement,
        close_area=0.12,
        follow_area=0.30,
        center_tolerance=0.15,
        max_steps=None
    ):
        self.perception = perception
        self.movement = movement
        self.close_area = float(close_area)
        self.follow_area = float(follow_area)
        self._follow_holding = False
        self.center_tolerance = float(center_tolerance)
        self.max_steps = max_steps

        self._active = threading.Event()
        self._cancel = threading.Event()
        self._motion_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._worker = None
        self._generation = 0
        self._last_command = None
        self._last_command_time = 0.0
        self._steering_angular = 0.0
        self._status = {
            "active": False,
            "behavior": "idle",
            "target": None,
            "state": "idle",
            "message": "No visual navigation task is active.",
            "perception_source": None
        }

    def _set_status(self, **values):
        with self._state_lock:
            self._status.update(values)

    def get_status(self):
        with self._state_lock:
            return dict(self._status)

    def _command_move(self, linear, angular, generation):
        command = (float(linear), float(angular))
        with self._motion_lock:
            if self._cancel.is_set() or generation != self._generation:
                return False

            # Manual movement uses continuous controller commands. Navigation
            # does the same: send only when the steering command changes, then
            # explicitly stop through the shared controller when needed. This
            # avoids repeated BLE writes and timed-stop cancellation races.
            if command == self._last_command:
                return True

            try:
                self.movement.move(
                    linear=command[0],
                    angular=command[1]
                )
            except Exception as error:
                print(
                    f"[NAV] Movement command failed "
                    f"(linear={command[0]:.2f}, angular={command[1]:.2f}): "
                    f"{type(error).__name__}: {error}",
                    flush=True
                )
                raise

            self._last_command = command
            self._last_command_time = time.monotonic()
            print(
                f"[NAV] Continuous movement: "
                f"linear={command[0]:.2f}, angular={command[1]:.2f}"
            )
            return True

    def _stop_motion(self, force=False, generation=None):
        with self._motion_lock:
            if generation is not None and generation != self._generation:
                return False
            if self._last_command is None and not force:
                return True
            self.movement.stop()
            self._last_command = None
            self._last_command_time = 0.0
            print("[NAV] Motors stopped through shared motion controller.")
            return True

    @staticmethod
    def _area_ratio(box, width, height):
        x1, y1, x2, y2 = box
        return (
            max(0, x2 - x1) * max(0, y2 - y1)
        ) / float(max(1, width * height))

    @staticmethod
    def _normalize_detection(detection, width, height):
        x1, y1, x2, y2 = detection["box"]
        center_x = (x1 + x2) / 2.0
        return {
            **detection,
            "center": [center_x / width, ((y1 + y2) / 2.0) / height],
            "area_ratio": NavigationController._area_ratio(
                detection["box"], width, height
            )
        }

    @staticmethod
    def _select_target(targets, previous_box=None, previous_id=None):
        if not targets:
            return None

        if previous_id is not None and previous_id != -1:
            same_track = [
                obj for obj in targets
                if (
                    obj.get("id") == previous_id
                    and obj.get("source") == "rtdetr_bytetrack"
                )
            ]
            if same_track:
                return max(
                    same_track,
                    key=lambda obj: obj.get("confidence", 0.0)
                )

        if previous_box is None:
            return max(
                targets,
                key=lambda obj: (
                    obj.get("confidence", 0.0),
                    obj.get("area_ratio", 0.0)
                )
            )

        ranked = sorted(
            targets,
            key=lambda obj: (
                box_iou(previous_box, obj["box"]),
                obj.get("confidence", 0.0),
                obj.get("area_ratio", 0.0)
            ),
            reverse=True
        )
        # If several same-class objects are visible and none overlaps the
        # last known target, do not silently switch navigation to another one.
        if len(ranked) > 1 and box_iou(previous_box, ranked[0]["box"]) < 0.05:
            return None
        return ranked[0]

    def _find_target(
        self, target, width, height, allow_florence,
        previous_box=None, previous_id=None
    ):
        detections = self.perception.find_target(
            target,
            allow_florence=allow_florence
        )
        normalized = [
            self._normalize_detection(detection, width, height)
            for detection in detections
        ]
        return self._select_target(
            normalized,
            previous_box=previous_box,
            previous_id=previous_id
        )

    def _steer_or_advance(self, target, behavior, generation, stop_area_ratio=None):
        error = target["center"][0] - 0.5
        linear_speed = MAX_LINEAR_SPEED

        # Use proportional, smoothed steering while continuing forward. A
        # bounded angular command avoids full-speed pivot turns that rotate
        # the camera away from the target and trigger repeated reacquisition.
        if abs(error) <= STEERING_DEADBAND:
            desired_angular = 0.0
        else:
            desired_angular = max(
                -MAX_ANGULAR_SPEED,
                min(MAX_ANGULAR_SPEED, -error * STEERING_GAIN)
            )
        angular = (
            self._steering_angular * (1.0 - STEERING_SMOOTHING)
            + desired_angular * STEERING_SMOOTHING
        )
        if abs(angular) < 0.015:
            angular = 0.0
        self._steering_angular = angular

        desired_area = (
            float(stop_area_ratio) if stop_area_ratio is not None
            else (self.follow_area if behavior == "follow" else self.close_area)
        )

        if behavior == "approach" and target["area_ratio"] >= desired_area:
            self._stop_motion(generation=generation)
            self._set_status(
                state="arrived",
                message=f"Reached a visually close approach to {target['label']}."
            )
            print("[NAV] Approach threshold reached.")
            return False

        if behavior == "follow":
            area = target["area_ratio"]
            resume_area = desired_area * 0.80
            if self._follow_holding:
                # Stay stopped inside the hysteresis band. Resume only when
                # the target is visibly farther away than the hold threshold.
                if area > resume_area:
                    # Maintain alignment while holding distance. If the
                    # target walks sideways, pivot gently toward it without
                    # driving closer; if centered, remain fully stopped.
                    if abs(error) > self.center_tolerance:
                        self._command_move(0.0, angular, generation)
                        state = "reorienting"
                        message = (
                            f"Keeping {target['label']} centered while "
                            "holding distance."
                        )
                    else:
                        self._stop_motion(generation=generation)
                        state = "holding"
                        message = (
                            f"Holding position near {target['label']}; "
                            "monitoring for it to move."
                        )
                    self._set_status(
                        state=state,
                        message=message,
                        target_area=round(area, 4)
                    )
                    return True
                self._follow_holding = False
                print(
                    f"[NAV] Follow target moved away "
                    f"(area={area:.3f}); resuming movement."
                )

            if area >= desired_area:
                self._follow_holding = True
                self._stop_motion(generation=generation)
                self._set_status(
                    state="holding",
                    message=(
                        f"Close enough to {target['label']}; holding position "
                        "while continuing to track it."
                    ),
                    target_area=round(area, 4)
                )
                return True

        return self._command_move(linear_speed, angular, generation)

    def navigate(self, target, behavior="approach", max_steps=None, stop_area_ratio=None):
        target = str(target).strip()
        behavior = str(behavior).strip().lower()
        if not target:
            return {"success": False, "message": "Navigation target is empty."}
        if behavior not in ("approach", "follow"):
            return {"success": False, "message": "Behavior must be approach or follow."}
        if stop_area_ratio is not None:
            try:
                stop_area_ratio = float(stop_area_ratio)
            except (TypeError, ValueError):
                return {"success": False, "message": "stop_area_ratio must be a number between 0.01 and 0.90."}
            if not 0.01 <= stop_area_ratio <= 0.90:
                return {"success": False, "message": "stop_area_ratio must be between 0.01 and 0.90."}
        if self._active.is_set():
            return {
                "success": False,
                "message": "A visual navigation task is already active. Stop it before starting another."
            }

        self._generation += 1
        generation = self._generation
        self._cancel.clear()
        self._steering_angular = 0.0
        self._follow_holding = False
        self._active.set()

        try:
            with self._motion_lock:
                self.movement.stop()
                self._last_command = None
                self._last_command_time = 0.0
        except Exception as error:
            self._active.clear()
            return {"success": False, "message": f"Could not take motion control: {error}"}

        self._set_status(
            active=True,
            behavior=behavior,
            target=target,
            state="starting",
            message=f"Starting {behavior} for {target}.",
            perception_source=None,
            target_id=None
        )
        self._worker = threading.Thread(
            target=self._navigation_worker,
            args=(target, behavior, max_steps, stop_area_ratio, generation),
            name="robot-visual-navigation",
            daemon=True
        )
        self._worker.start()
        return {
            "success": True,
            "status": "started",
            "behavior": behavior,
            "target": target
        }

    def _navigation_worker(self, target, behavior, max_steps, stop_area_ratio, generation):
        try:
            self._navigation_loop(target, behavior, max_steps, stop_area_ratio, generation)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"[NAV] Navigation error: {message}", flush=True)
            traceback.print_exc()
            if generation == self._generation:
                self._set_status(state="error", message=message)
        finally:
            # An obsolete worker must never stop a newer manual command or
            # sequence after the user has cancelled/replaced visual navigation.
            try:
                self._stop_motion(force=True, generation=generation)
            except Exception as stop_error:
                print(
                    f"[NAV] Cleanup stop failed: "
                    f"{type(stop_error).__name__}: {stop_error}",
                    flush=True
                )
                traceback.print_exc()
            if generation == self._generation:
                target_id = self.get_status().get("target_id")
                if target_id is not None:
                    self.perception.stop_tracking(target_id)
                self._active.clear()
                status = self.get_status()
                final_state = status.get("state")
                if final_state not in (
                    "arrived", "stopped", "target_lost", "target_not_found",
                    "error", "limit_reached"
                ):
                    final_state = "completed"
                self._set_status(active=False, state=final_state)
                print(f"[NAV] {behavior.title()} task ended: {final_state}.")

    def _navigation_loop(self, target, behavior, max_steps, stop_area_ratio, generation):
        if self._cancel.is_set() or generation != self._generation:
            return

        self._set_status(
            state="loading_perception",
            message="Waiting for the fast object detector."
        )
        if not self.perception.wait_for_fast_model(timeout=120.0):
            status = self.perception.get_status()
            error = status.get("fast_model_error")
            self._set_status(
                state="error",
                message=(
                    "Fast object detector is unavailable. "
                    f"{error or 'No detector result was produced.'}"
                )
            )
            return

        observation = self.perception.get_observation()
        if observation is None:
            self._set_status(
                state="error",
                message="Camera frame unavailable."
            )
            return

        height, width = observation["image"].shape[:2]
        step_limit = max_steps if max_steps is not None else self.max_steps
        if step_limit is not None:
            step_limit = max(1, min(int(step_limit), 10000))

        print(f"[NAV] {behavior.title()} target: {target}")
        self._set_status(
            state="searching",
            message=f"Searching for {target}: fast detector first, Florence fallback."
        )

        target_object = self._find_target(
            target, width, height, allow_florence=True
        )
        if self._cancel.is_set() or generation != self._generation:
            return
        if target_object is None:
            self._set_status(
                state="target_not_found",
                message=f"Could not find {target} with the fast detector or Florence-2."
            )
            return

        # Navigation owns its own stable identity. It does not reuse the
        # world-model ID or the detector's ByteTrack ID as tracker identity.
        target_id = f"navigation-{generation}"
        target_object["_tracking_id"] = target_id
        target_object["_detector_id"] = (
            target_object.get("id")
            if target_object.get("source") == "rtdetr_bytetrack"
            else None
        )
        tracking = self.perception.start_tracking(target_object)
        last_seen = time.monotonic()
        last_florence_attempt = last_seen
        florence_attempted_during_loss = False
        # Semantic checks run in the background. Optical flow remains the
        # high-rate path; Florence periodically re-anchors its box without
        # holding up steering or motor commands.
        semantic_check = None
        next_semantic_check = last_seen + 1.5
        semantic_expansion = 2.5
        step = 0

        self._set_status(
            state="tracking",
            message=f"Tracking {target_object.get('label', target)}.",
            perception_source=target_object.get("source"),
            target_id=target_id
        )
        print(
            f"[NAV] Acquired '{target_object.get('label', target)}' "
            f"using {target_object.get('source', 'unknown')}."
        )
        if not tracking:
            print(
                "[NAV] Optical-flow initialization failed; "
                "navigation will use fresh detector reacquisition."
            )

        while not self._cancel.is_set() and generation == self._generation:
            camera_status = self.perception.get_status()
            frame_age = camera_status.get("frame_age_seconds")
            if (
                not camera_status.get("running")
                or frame_age is None
                or frame_age > 1.5
            ):
                self._stop_motion(generation=generation)
                self._set_status(
                    state="error",
                    message=(
                        "Camera observations are unavailable or stale "
                        f"(frame age={frame_age!r}s); navigation stopped."
                    )
                )
                return

            if step_limit is not None and step >= step_limit:
                self._stop_motion(generation=generation)
                self._set_status(
                    state="limit_reached",
                    message="Navigation step limit reached."
                )
                return
            step += 1

            tracked = (
                self.perception.get_tracked_target(target_id)
                if tracking else None
            )
            if self._cancel.is_set() or generation != self._generation:
                return

            now = time.monotonic()
            if semantic_check is not None and semantic_check["future"].done():
                try:
                    result = semantic_check["future"].result()
                    # Compare against the exact box used to place the
                    # Florence crop, not the newer box at inference completion.
                    predicted_box = semantic_check["reference_box"]
                    offset_x, offset_y = semantic_check["offset"]
                    detections = result.get("detections", [])
                    crop_width, crop_height = semantic_check["crop_size"]
                    frame_height, frame_width = semantic_check["frame"].shape[:2]
                    wide_search = (
                        crop_width * crop_height
                        >= 0.80 * frame_width * frame_height
                    )
                    candidates = []
                    for detection in result.get("detections", []):
                        local_box = detection.get("box")
                        if not local_box or len(local_box) != 4:
                            continue
                        full_box = [
                            int(local_box[0] + offset_x),
                            int(local_box[1] + offset_y),
                            int(local_box[2] + offset_x),
                            int(local_box[3] + offset_y)
                        ]
                        overlap = box_iou(full_box, predicted_box)
                        old_cx = (predicted_box[0] + predicted_box[2]) / 2.0
                        old_cy = (predicted_box[1] + predicted_box[3]) / 2.0
                        new_cx = (full_box[0] + full_box[2]) / 2.0
                        new_cy = (full_box[1] + full_box[3]) / 2.0
                        center_distance = (
                            (new_cx - old_cx) ** 2
                            + (new_cy - old_cy) ** 2
                        ) ** 0.5
                        old_diagonal = max(
                            1.0,
                            (
                                (predicted_box[2] - predicted_box[0]) ** 2
                                + (predicted_box[3] - predicted_box[1]) ** 2
                            ) ** 0.5
                        )
                        if (
                            overlap >= 0.02
                            or center_distance <= max(60.0, old_diagonal * 0.75)
                            or (wide_search and len(detections) == 1)
                        ):
                            candidates.append((overlap, -center_distance, detection, full_box))

                    if candidates:
                        _, _, detection, detected_box = max(
                            candidates, key=lambda item: (item[0], item[1])
                        )
                        # The Florence result belongs to the older request
                        # frame. Carry its corrected geometry forward using
                        # the flow displacement/scale since that frame, then
                        # initialize on the current camera frame.
                        current_observation = self.perception.get_observation()
                        current_box = (
                            tracked.get("box") if tracked is not None
                            else target_object.get("box")
                        )
                        if current_observation is None or not current_box:
                            current_observation = None
                            semantic_expansion = 8.0
                            semantic_check = None
                            next_semantic_check = now + FLORENCE_RECHECK_INTERVAL
                            continue

                        ref_width = max(1.0, predicted_box[2] - predicted_box[0])
                        ref_height = max(1.0, predicted_box[3] - predicted_box[1])
                        current_width = max(1.0, current_box[2] - current_box[0])
                        current_height = max(1.0, current_box[3] - current_box[1])
                        scale_x = max(0.5, min(2.0, current_width / ref_width))
                        scale_y = max(0.5, min(2.0, current_height / ref_height))
                        ref_cx = (predicted_box[0] + predicted_box[2]) / 2.0
                        ref_cy = (predicted_box[1] + predicted_box[3]) / 2.0
                        current_cx = (current_box[0] + current_box[2]) / 2.0
                        current_cy = (current_box[1] + current_box[3]) / 2.0
                        detected_cx = (detected_box[0] + detected_box[2]) / 2.0
                        detected_cy = (detected_box[1] + detected_box[3]) / 2.0
                        corrected_width = (
                            detected_box[2] - detected_box[0]
                        ) * scale_x
                        corrected_height = (
                            detected_box[3] - detected_box[1]
                        ) * scale_y
                        corrected_cx = detected_cx + current_cx - ref_cx
                        corrected_cy = detected_cy + current_cy - ref_cy
                        current_height_px, current_width_px = (
                            current_observation["image"].shape[:2]
                        )
                        full_box = [
                            max(0, int(round(corrected_cx - corrected_width / 2.0))),
                            max(0, int(round(corrected_cy - corrected_height / 2.0))),
                            min(current_width_px, int(round(corrected_cx + corrected_width / 2.0))),
                            min(current_height_px, int(round(corrected_cy + corrected_height / 2.0)))
                        ]
                        if full_box[2] <= full_box[0] or full_box[3] <= full_box[1]:
                            semantic_expansion = 8.0
                            semantic_check = None
                            next_semantic_check = now + FLORENCE_RECHECK_INTERVAL
                            continue

                        correction = {
                            **detection,
                            "box": full_box,
                            "center": [
                                (full_box[0] + full_box[2]) // 2,
                                (full_box[1] + full_box[3]) // 2
                            ],
                            "source": "florence2_reanchor",
                            "_tracking_id": target_id,
                            "_detector_id": None,
                            "_tracking_frame": current_observation["image"],
                            "_frame_timestamp": current_observation["timestamp"]
                        }
                        if self.perception.start_tracking(correction):
                            target_object = correction
                            tracked = correction
                            tracking = True
                            semantic_expansion = 2.5
                            last_seen = now
                            print(
                                "[NAV] Florence semantically re-anchored "
                                f"'{target}' at {full_box}."
                            )
                            self._set_status(
                                state="tracking",
                                message=f"Florence corrected the tracked box for {target}.",
                                perception_source="florence2_reanchor",
                                target_id=target_id
                            )
                    else:
                        # Widen the next semantic search to the full frame.
                        # This recovers when optical flow has drifted far
                        # enough that the target is outside the local crop.
                        semantic_expansion = 8.0
                        print(
                            f"[NAV] Florence check did not find a plausible "
                            f"match for '{target}'; widening the next check."
                        )
                except Exception as error:
                    print(
                        f"[NAV] Florence re-anchor failed: "
                        f"{type(error).__name__}: {error}"
                    )
                semantic_check = None
                next_semantic_check = now + FLORENCE_RECHECK_INTERVAL

            if (
                semantic_check is None
                and tracking
                and tracked is not None
                and now >= next_semantic_check
            ):
                try:
                    request = self.perception.request_tracking_correction(
                        target,
                        tracked.get("box", target_object.get("box")),
                        expansion=semantic_expansion
                    )
                    if request is not None:
                        semantic_check = request
                except Exception as error:
                    print(
                        f"[NAV] Could not schedule Florence re-anchor: {error}"
                    )
                next_semantic_check = now + FLORENCE_RECHECK_INTERVAL

            if tracked is None:
                # Reacquisition is a fresh fast-detector query. The target
                # tracker is restarted with the exact frame associated with
                # that detector result.
                candidate = self._find_target(
                    target,
                    width,
                    height,
                    allow_florence=False,
                    previous_box=target_object.get("box"),
                    previous_id=target_object.get("_detector_id")
                )
                if self._cancel.is_set() or generation != self._generation:
                    return

                if candidate is not None:
                    candidate["_tracking_id"] = target_id
                    candidate["_detector_id"] = (
                        candidate.get("id")
                        if candidate.get("source") == "rtdetr_bytetrack"
                        else None
                    )
                    target_object = candidate
                    tracking = self.perception.start_tracking(candidate)
                    tracked = candidate
                    last_seen = time.monotonic()
                    florence_attempted_during_loss = False
                    source = (
                        "optical_flow" if tracking
                        else candidate.get("source", "rtdetr_bytetrack")
                    )
                    self._set_status(
                        state="tracking",
                        message=f"Reacquired {candidate.get('label', target)}.",
                        perception_source=source,
                        target_id=target_id
                    )
                    print(f"[NAV] Reacquired target using {source}.")
                else:
                    now = time.monotonic()
                    lost_for = now - last_seen

                    # Preserve the last gentle movement briefly during a
                    # single-frame tracker dropout. Stop only after the
                    # configured motion grace period has actually elapsed.
                    if lost_for >= TARGET_LOSS_MOTION_GRACE:
                        self._stop_motion(generation=generation)
                    if lost_for >= TARGET_LOST_GRACE:
                        self._set_status(
                            state="searching",
                            message=(
                                f"Target {target} temporarily lost. "
                                "Searching with RT-DETR before Florence-2."
                            )
                        )

                    # Florence-origin targets often are not represented
                    # by the fast detector. Give Florence one prompt
                    # reacquisition attempt after the short loss grace for
                    # BOTH approach and follow, rather than making follow
                    # wait for the five-second periodic retry.
                    should_try_florence = (
                        (
                            lost_for >= TARGET_LOST_GRACE
                            and not florence_attempted_during_loss
                        )
                        or now - last_florence_attempt >= FLORENCE_RETRY_INTERVAL
                    )
                    if should_try_florence:
                        candidate = self._find_target(
                            target,
                            width,
                            height,
                            allow_florence=True,
                            previous_box=target_object.get("box"),
                            previous_id=target_object.get("_detector_id")
                        )
                        last_florence_attempt = time.monotonic()
                        florence_attempted_during_loss = True
                        if candidate is not None:
                            candidate["_tracking_id"] = target_id
                            candidate["_detector_id"] = (
                                candidate.get("id")
                                if candidate.get("source") == "rtdetr_bytetrack"
                                else None
                            )
                            target_object = candidate
                            tracking = self.perception.start_tracking(candidate)
                            tracked = candidate
                            last_seen = time.monotonic()
                            source = (
                                "optical_flow" if tracking
                                else candidate.get("source", "florence2")
                            )
                            self._set_status(
                                state="tracking",
                                message=f"Reacquired {candidate.get('label', target)}.",
                                perception_source=source,
                                target_id=target_id
                            )
                            print(f"[NAV] Reacquired target using {source}.")

                    if tracked is None:
                        if (
                            behavior == "approach"
                            and time.monotonic() - last_seen >= TARGET_LOST_GRACE
                        ):
                            self._set_status(
                                state="target_lost",
                                message=(
                                    f"Could not reacquire {target}; "
                                    "approach stopped."
                                )
                            )
                            return
                        time.sleep(OBSERVATION_DELAY)
                        continue

            last_seen = time.monotonic()
            target_object = self._normalize_detection(
                tracked, width, height
            )
            tracking_source = tracked.get("source", "optical_flow")
            self._set_status(
                state="tracking",
                message=f"Tracking {target_object.get('label', target)}.",
                perception_source=tracking_source,
                target_area=round(target_object["area_ratio"], 4),
                target_horizontal=round(target_object["center"][0], 3)
            )

            if not self._steer_or_advance(
                target_object, behavior, generation, stop_area_ratio=stop_area_ratio
            ):
                if behavior == "approach":
                    return

            time.sleep(OBSERVATION_DELAY)

        self._stop_motion(generation=generation)
        if generation == self._generation:
            self._set_status(
                state="stopped",
                message="Visual navigation stopped."
            )

    def stop(self):
        print("[NAV] Stop requested.")
        self._generation += 1
        self._cancel.set()
        generation = self._generation
        target_id = self.get_status().get("target_id")
        self._stop_motion(force=True, generation=generation)
        if target_id is not None:
            self.perception.stop_tracking(target_id)
        self._active.clear()
        self._set_status(
            active=False,
            state="stopped",
            message="Visual navigation stop requested.",
            target_id=None,
            perception_source=None
        )
        return {
            "success": True,
            "message": "Visual navigation stop requested; the previous worker cannot issue further movement."
        }


class NavigationTools:
    """Expose target-directed visual navigation as an AI-selectable capability."""

    def __init__(self, registry, perception, movement):
        self.controller = NavigationController(perception, movement)
        registry.register(
            name="drive_toward_target",
            description=(
                "Autonomously find a named visual target and drive toward it using "
                "the existing fast detector, Florence fallback, optical-flow tracking, "
                "and shared motor controller. The robot steers toward the target and "
                "stops when its apparent image area reaches stop_area_ratio. This is "
                "one general target-navigation capability. Set maintain_target=true "
                "when the goal requires keeping the target at a relatively stable visual "
                "size; when it gets close, the motors pause but tracking continues, "
                "and movement resumes automatically after the target moves farther away. "
                "With maintain_target=false, it stops at the selected size threshold and "
                "ends the one-time approach. Choose the target and visual threshold "
                "appropriate to the goal. You may "
                "instead combine perception tools and move_robot yourself."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "The object or visual target to drive toward."
                    },
                    "maintain_target": {
                        "type": "boolean",
                        "description": "Keep tracking and adjust movement to maintain the target near the chosen apparent image size instead of ending when it is reached."
                    },
                    "stop_area_ratio": {
                        "type": "number",
                        "minimum": 0.01,
                        "maximum": 0.90,
                        "description": (
                            "Optional fraction of the camera image occupied by the "
                            "target for the stop/hold threshold. Defaults to 0.12 for a "
                            "one-time approach and 0.30 when maintain_target is true. "
                            "This is a relative visual-size threshold, not a measured distance."
                        )
                    }
                },
                "required": ["target"]
            },
            handler=self.drive_toward_target
        )
        registry.register(
            name="get_navigation_status",
            description="Get the current state, target, and result of visual target navigation.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status
        )
        registry.register(
            name="stop_navigation",
            description="Cancel visual target navigation and stop its motor commands.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop
        )

    def drive_toward_target(self, target, stop_area_ratio=None, maintain_target=False):
        current = self.controller.get_status()
        if current.get("active"):
            if str(current.get("target", "")).strip().lower() == str(target).strip().lower():
                return {
                    "success": True,
                    "status": "already_running",
                    "target": target,
                    "message": "Visual navigation for this target is already active.",
                }
            return {
                "success": False,
                "message": (
                    "Another visual-navigation target is active. Call stop_robot "
                    "before replacing it."
                ),
                "active_target": current.get("target"),
            }
        return self.controller.navigate(
            target=target,
            behavior="follow" if maintain_target else "approach",
            stop_area_ratio=stop_area_ratio
        )

    def get_status(self):
        return self.controller.get_status()

    def stop(self):
        return self.controller.stop()


def register_navigation_tools(registry, perception, movement):
    return NavigationTools(registry, perception, movement)
