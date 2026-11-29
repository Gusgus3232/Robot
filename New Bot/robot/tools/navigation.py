import threading
import time
import traceback

from perception.spatial import box_iou


OBSERVATION_DELAY = 0.08
TARGET_LOST_GRACE = 1.0
TARGET_LOSS_MOTION_GRACE = 0.25
MAX_LINEAR_SPEED = 1.0
MAX_ANGULAR_SPEED = 0.50
SEARCH_ACTIVE_BUDGET = 14.0
SEARCH_PULSE_SECONDS = 0.28
SEARCH_FRAME_WAIT = 2.0
SEARCH_REVERSE_INTERVAL = 3.5
SEARCH_MAX_WALL_TIME = 55.0
STEERING_GAIN = 1.8
STEERING_SMOOTHING = 0.35
STEERING_DEADBAND = 0.04


class NavigationController:
    """Visual approach/follow using YOLOE + ByteTrack and shared motion API."""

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
        # Remember target bearing relative to the camera and integrate our
        # own commanded turns. Learn the bearing/turn relationship from
        # successive observations of the same ByteTrack identity.
        self._last_seen_bearing = None
        self._last_seen_track_id = None
        self._rotation_since_last_seen = 0.0
        self._bearing_per_rotation_unit = None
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

    def _accumulate_rotation(self, now=None):
        """Integrate commanded yaw since the most recent visual observation."""
        now = time.monotonic() if now is None else now
        if self._last_command is None:
            return
        elapsed = max(0.0, now - self._last_command_time)
        self._rotation_since_last_seen += self._last_command[1] * elapsed
        self._last_command_time = now

    def _remember_target(self, target):
        """Remember the last image bearing and learn how turn commands move it."""
        center = target.get("center")
        if not isinstance(center, (list, tuple)) or not center:
            return
        try:
            bearing = max(0.0, min(1.0, float(center[0])))
        except (TypeError, ValueError):
            return

        self._accumulate_rotation()
        track_id = target.get("id")
        rotation = self._rotation_since_last_seen
        if (
            self._last_seen_bearing is not None
            and track_id is not None
            and track_id == self._last_seen_track_id
            and abs(rotation) >= 0.025
        ):
            sample = (bearing - self._last_seen_bearing) / rotation
            # Reject implausible samples: a moving target can otherwise corrupt
            # the estimate. Smooth accepted measurements over multiple frames.
            if 0.03 <= abs(sample) <= 3.0:
                if self._bearing_per_rotation_unit is None:
                    self._bearing_per_rotation_unit = sample
                else:
                    self._bearing_per_rotation_unit = (
                        0.75 * self._bearing_per_rotation_unit + 0.25 * sample
                    )

        self._last_seen_bearing = bearing
        self._last_seen_track_id = track_id
        self._rotation_since_last_seen = 0.0

    def _command_move(self, linear, angular, generation):
        command = (float(linear), float(angular))
        with self._motion_lock:
            self._accumulate_rotation()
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
            self._accumulate_rotation()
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
                    and obj.get("source") == "yoloe_bytetrack"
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
        # Do not silently switch to a different same-class object after a
        # dropout. Require overlap or a reasonably nearby box center.
        best = ranked[0]
        overlap = box_iou(previous_box, best["box"])
        px1, py1, px2, py2 = [float(value) for value in previous_box]
        bx1, by1, bx2, by2 = [float(value) for value in best["box"]]
        previous_diagonal = (
            max(1.0, px2 - px1) ** 2 + max(1.0, py2 - py1) ** 2
        ) ** 0.5
        previous_center = ((px1 + px2) / 2.0, (py1 + py2) / 2.0)
        best_center = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)
        distance = (
            (best_center[0] - previous_center[0]) ** 2
            + (best_center[1] - previous_center[1]) ** 2
        ) ** 0.5
        if overlap < 0.02 and distance > max(70.0, previous_diagonal * 0.85):
            return None
        return best

    def _find_target(self, target, width, height, previous_box=None, previous_id=None):
        detections = self.perception.find_target(target)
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

    def _search_for_target(
        self, target, width, height, generation, previous_box=None,
        previous_id=None, search_budget_seconds=SEARCH_ACTIVE_BUDGET,
        initial_direction="learned"
    ):
        """Run a frame-stepped visual sweep without driving forward."""
        self._set_status(
            state="searching",
            message=f"Scanning for {target}; checking each fresh detector frame."
        )
        self._stop_motion(generation=generation)
        self._accumulate_rotation()

        # Predict the last-seen bearing after accounting for our own turn
        # commands. The bearing/turn scale is learned from image motion while
        # the same ByteTrack identity is visible; otherwise the last screen
        # position remains a directional hint, not a heading measurement.
        last_bearing = self._last_seen_bearing
        if last_bearing is None and previous_box is not None:
            x1, _, x2, _ = [float(value) for value in previous_box]
            last_bearing = ((x1 + x2) / 2.0) / max(1, width)
        predicted_bearing = last_bearing
        if predicted_bearing is not None and self._bearing_per_rotation_unit is not None:
            predicted_bearing += (
                self._bearing_per_rotation_unit * self._rotation_since_last_seen
            )
            predicted_bearing = max(0.0, min(1.0, predicted_bearing))

        if initial_direction == "left":
            direction = 1.0
        elif initial_direction == "right":
            direction = -1.0
        elif predicted_bearing is not None:
            # Positive angular commands turn toward the left in the steering
            # convention already used by this controller.
            direction = 1.0 if predicted_bearing < 0.5 else -1.0
        else:
            direction = 1.0

        self._set_status(
            search_direction="left" if direction > 0 else "right",
            search_effort_seconds=search_budget_seconds,
            last_seen_bearing=last_bearing,
            predicted_bearing=predicted_bearing
        )
        active_turn = 0.0
        phase_turn = 0.0
        started = time.monotonic()
        last_evaluated_frame = 0.0
        while (
            active_turn < search_budget_seconds
            and time.monotonic() - started < SEARCH_MAX_WALL_TIME
            and not self._cancel.is_set()
            and generation == self._generation
        ):
            camera_status = self.perception.get_status()
            frame_age = camera_status.get("frame_age_seconds")
            detection_age = camera_status.get("fast_detection_age_seconds")
            if (
                not camera_status.get("running")
                or frame_age is None
                or frame_age > 1.5
                or detection_age is None
                or detection_age > 1.5
            ):
                self._stop_motion(generation=generation)
                raise RuntimeError(
                    "Search stopped because camera or YOLOE observations became stale "
                    f"(camera={frame_age!r}s, detection={detection_age!r}s)."
                )

            # Evaluate each detector snapshot once. The old loop repeatedly
            # queried the same cached frame while YOLOE processed the next one.
            snapshot = self.perception.get_fast_snapshot()
            if snapshot is not None and snapshot["timestamp"] > last_evaluated_frame:
                last_evaluated_frame = snapshot["timestamp"]
                candidate = self._find_target(target, width, height)
                if candidate is not None:
                    self._stop_motion(generation=generation)
                    self._remember_target(self._normalize_detection(candidate, width, height))
                    print(
                        f"[NAV] Search reacquired '{candidate.get('label', target)}' "
                        f"(track {candidate.get('id')}) after {active_turn:.1f}s of rotation.",
                        flush=True
                    )
                    return candidate

            # Rotate briefly, stop, and let YOLOE analyze a stable frame before
            # the next pulse. This reduces the chance of sweeping past the target
            # between sparse inference results.
            pulse = min(SEARCH_PULSE_SECONDS, search_budget_seconds - active_turn)
            pulse_started = time.monotonic()
            if not self._command_move(0.0, direction * MAX_ANGULAR_SPEED, generation):
                return None
            while (
                time.monotonic() - pulse_started < pulse
                and not self._cancel.is_set()
                and generation == self._generation
            ):
                time.sleep(0.01)
            pulse_elapsed = min(pulse, max(0.0, time.monotonic() - pulse_started))
            active_turn += pulse_elapsed
            phase_turn += pulse_elapsed
            self._stop_motion(generation=generation)
            self._set_status(
                search_direction="left" if direction > 0 else "right",
                search_active_seconds=round(active_turn, 2)
            )
            # Frame timestamps share the camera's monotonic clock. Ignore any
            # detector result captured during the rotation pulse; evaluate only
            # a frame captured after the robot has stopped.
            stopped_at = time.monotonic()
            last_evaluated_frame = max(last_evaluated_frame, stopped_at)

            # Do not issue another turn until a newer detector frame has arrived.
            frame_deadline = min(
                time.monotonic() + SEARCH_FRAME_WAIT,
                started + SEARCH_MAX_WALL_TIME
            )
            while (
                time.monotonic() < frame_deadline
                and not self._cancel.is_set()
                and generation == self._generation
            ):
                snapshot = self.perception.get_fast_snapshot()
                if snapshot is not None and snapshot["timestamp"] > last_evaluated_frame:
                    last_evaluated_frame = snapshot["timestamp"]
                    candidate = self._find_target(target, width, height)
                    if candidate is not None:
                        self._stop_motion(generation=generation)
                        self._remember_target(self._normalize_detection(candidate, width, height))
                        print(
                            f"[NAV] Search reacquired '{candidate.get('label', target)}' "
                            f"(track {candidate.get('id')}) after {active_turn:.1f}s of rotation.",
                            flush=True
                        )
                        return candidate
                    break
                time.sleep(0.02)

            # Reverse periodically to cover the region from both directions
            # instead of committing the entire search to one continuous spin.
            if phase_turn >= SEARCH_REVERSE_INTERVAL:
                direction *= -1.0
                phase_turn = 0.0
                self._set_status(
                    search_direction="left" if direction > 0 else "right",
                    message=f"Continuing the search for {target} from the opposite direction."
                )

        self._stop_motion(generation=generation)
        return None

    def navigate(
        self, target, behavior="approach", max_steps=None, stop_area_ratio=None,
        search_budget_seconds=SEARCH_ACTIVE_BUDGET,
        initial_search_direction="learned"
    ):
        target = str(target).strip()
        behavior = str(behavior).strip().lower()
        if not target:
            return {"success": False, "message": "Navigation target is empty."}
        if behavior not in ("approach", "follow", "search"):
            return {"success": False, "message": "Behavior must be approach, follow, or search."}
        try:
            search_budget_seconds = float(search_budget_seconds)
        except (TypeError, ValueError):
            return {"success": False, "message": "search_budget_seconds must be between 4 and 30."}
        if not 4.0 <= search_budget_seconds <= 30.0:
            return {"success": False, "message": "search_budget_seconds must be between 4 and 30."}
        initial_search_direction = str(initial_search_direction).strip().lower()
        if initial_search_direction not in {"learned", "left", "right"}:
            return {"success": False, "message": "initial_search_direction must be learned, left, or right."}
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
        self._last_seen_bearing = None
        self._last_seen_track_id = None
        self._rotation_since_last_seen = 0.0
        self._bearing_per_rotation_unit = None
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
            args=(
                target, behavior, max_steps, stop_area_ratio,
                search_budget_seconds, initial_search_direction, generation
            ),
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

    def _navigation_worker(
        self, target, behavior, max_steps, stop_area_ratio,
        search_budget_seconds, initial_search_direction, generation
    ):
        try:
            self._navigation_loop(
                target, behavior, max_steps, stop_area_ratio,
                search_budget_seconds, initial_search_direction, generation
            )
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
                    "arrived", "stopped", "target_found", "target_lost",
                    "target_not_found", "error", "limit_reached"
                ):
                    final_state = "completed"
                self._set_status(active=False, state=final_state)
                print(f"[NAV] {behavior.title()} task ended: {final_state}.")

    def _navigation_loop(
        self, target, behavior, max_steps, stop_area_ratio,
        search_budget_seconds, initial_search_direction, generation
    ):
        if self._cancel.is_set() or generation != self._generation:
            return

        self._set_status(
            state="loading_perception",
            message="Waiting for YOLOE + ByteTrack."
        )
        if not self.perception.wait_for_fast_model(timeout=120.0):
            status = self.perception.get_status()
            error = status.get("fast_model_error")
            self._set_status(
                state="error",
                message=f"YOLOE is unavailable: {error or 'No detector result was produced.'}"
            )
            return

        observation = self.perception.get_observation()
        if observation is None:
            self._set_status(state="error", message="Camera frame unavailable.")
            return

        height, width = observation["image"].shape[:2]
        step_limit = max_steps if max_steps is not None else self.max_steps
        if step_limit is not None:
            step_limit = max(1, min(int(step_limit), 10000))

        print(f"[NAV] {behavior.title()} target: {target}")
        self._set_status(
            state="searching",
            message=f"Searching for {target} with YOLOE + ByteTrack."
        )

        target_object = self._find_target(target, width, height)
        if self._cancel.is_set() or generation != self._generation:
            return
        if target_object is None:
            target_object = self._search_for_target(
                target, width, height, generation,
                search_budget_seconds=search_budget_seconds,
                initial_direction=initial_search_direction
            )
            if self._cancel.is_set() or generation != self._generation:
                return
            if target_object is None:
                self._set_status(
                    state="target_not_found",
                    message=f"Could not find {target} after an in-place visual search."
                )
                return

        # This session ID is local to navigation. The actual per-frame object
        # identity comes from YOLOE's ByteTrack ID and is refreshed every frame.
        target_id = f"navigation-{generation}"
        target_object["_tracking_id"] = target_id
        target_object["_tracking_query"] = target
        if not self.perception.start_tracking(target_object):
            self._set_status(
                state="error",
                message="YOLOE detected the target but did not provide a usable ByteTrack identity."
            )
            return

        self._remember_target(self._normalize_detection(target_object, width, height))
        last_seen = time.monotonic()
        step = 0
        self._set_status(
            state="tracking",
            message=f"Tracking {target_object.get('label', target)} with ByteTrack.",
            perception_source="yoloe_bytetrack",
            target_id=target_id
        )
        print(
            f"[NAV] Acquired '{target_object.get('label', target)}' "
            f"with YOLOE + ByteTrack (track {target_object.get('id')})."
        )

        if behavior == "search":
            self._stop_motion(generation=generation)
            self._set_status(
                state="target_found",
                message=f"Found {target_object.get('label', target)}. Motors are stopped.",
                detected_target={
                    "label": target_object.get("label", target),
                    "confidence": float(target_object.get("confidence", 0.0)),
                    "box": [float(value) for value in target_object.get("box", [])],
                    "track_id": target_object.get("id"),
                }
            )
            return

        while not self._cancel.is_set() and generation == self._generation:
            camera_status = self.perception.get_status()
            frame_age = camera_status.get("frame_age_seconds")
            detection_age = camera_status.get("fast_detection_age_seconds")
            if (
                not camera_status.get("running")
                or frame_age is None
                or frame_age > 1.5
                or detection_age is None
                or detection_age > 1.0
            ):
                self._stop_motion(generation=generation)
                self._set_status(
                    state="error",
                    message=(
                        "Camera or YOLOE observations are unavailable or stale "
                        f"(camera={frame_age!r}s, detection={detection_age!r}s); navigation stopped."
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

            tracked = self.perception.get_tracked_target(target_id)
            if self._cancel.is_set() or generation != self._generation:
                return

            now = time.monotonic()
            if tracked is None:
                candidate = self._find_target(
                    target,
                    width,
                    height,
                    previous_box=target_object.get("box"),
                    previous_id=target_object.get("id")
                )
                if candidate is not None:
                    candidate["_tracking_id"] = target_id
                    candidate["_tracking_query"] = target
                    if self.perception.start_tracking(candidate):
                        target_object = candidate
                        tracked = candidate
                        self._remember_target(self._normalize_detection(candidate, width, height))
                        last_seen = now
                        self._set_status(
                            state="tracking",
                            message=f"Reacquired {candidate.get('label', target)} with ByteTrack.",
                            perception_source="yoloe_bytetrack",
                            target_id=target_id
                        )
                        print(
                            f"[NAV] Reacquired target with ByteTrack "
                            f"(track {candidate.get('id')})."
                        )

                if tracked is None:
                    lost_for = now - last_seen
                    if lost_for >= TARGET_LOSS_MOTION_GRACE:
                        self._stop_motion(generation=generation)
                    if lost_for >= TARGET_LOST_GRACE:
                        candidate = self._search_for_target(
                            target,
                            width,
                            height,
                            generation,
                            previous_box=target_object.get("box"),
                            previous_id=target_object.get("id"),
                            search_budget_seconds=search_budget_seconds,
                            initial_direction="learned"
                        )
                        if self._cancel.is_set() or generation != self._generation:
                            return
                        if candidate is None:
                            self._set_status(
                                state="target_lost",
                                message=f"Could not find {target} after searching in place; navigation stopped."
                            )
                            return
                        candidate["_tracking_id"] = target_id
                        candidate["_tracking_query"] = target
                        if not self.perception.start_tracking(candidate):
                            self._set_status(
                                state="target_lost",
                                message=f"Found {target}, but ByteTrack could not resume its tracking session."
                            )
                            return
                        target_object = candidate
                        tracked = candidate
                        self._remember_target(self._normalize_detection(candidate, width, height))
                        last_seen = time.monotonic()
                        self._set_status(
                            state="tracking",
                            message=f"Reacquired {candidate.get('label', target)}; resuming navigation.",
                            perception_source="yoloe_bytetrack",
                            target_id=target_id
                        )
                        print(
                            f"[NAV] Resumed tracking after search "
                            f"(track {candidate.get('id')}).",
                            flush=True
                        )
                    else:
                        time.sleep(OBSERVATION_DELAY)
                        continue

            last_seen = now
            target_object = self._normalize_detection(tracked, width, height)
            self._remember_target(target_object)
            self._set_status(
                state="tracking",
                message=f"Tracking {target_object.get('label', target)} with YOLOE + ByteTrack.",
                perception_source="yoloe_bytetrack",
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
                "YOLOE + ByteTrack and the shared motor controller. The robot steers "
                "toward the target and "
                "stops when its apparent image area reaches stop_area_ratio. This is "
                "one general target-navigation capability. Set maintain_target=true "
                "when the goal requires keeping the target at a relatively stable visual "
                "size; when it gets close, the motors pause but tracking continues, "
                "and movement resumes automatically after the target moves farther away. "
                "With maintain_target=false, it stops at the selected size threshold and "
                "ends the one-time approach. Choose the target and visual threshold "
                "appropriate to the goal. If the target is not visible or is lost, "
                "the controller performs an adaptive, frame-stepped in-place search before failing. You may "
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
                    },
                    "search_effort_seconds": {
                        "type": "number",
                        "description": "Optional active rotation budget for initial acquisition or reacquisition, from 4 to 30 seconds."
                    },
                    "initial_search_direction": {
                        "type": "string",
                        "description": "Initial search direction: learned (default), left, or right."
                    }
                },
                "required": ["target"]
            },
            handler=self.drive_toward_target
        )
        registry.register(
            name="search_for_target",
            description=(
                "Start an adaptive in-place visual search for a named target. The robot "
                "uses its last observed image bearing and its learned response to prior "
                "turn commands when available, rotates in short pulses, alternates "
                "direction, and evaluates each fresh YOLOE frame before moving again. "
                "It never drives forward while searching. Choose the effort and initial "
                "direction based on the goal; learned is the normal starting choice. "
                "Poll get_navigation_status for the result."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "The object or visual target to search for."
                    },
                    "search_effort_seconds": {
                        "type": "number",
                        "description": "Active rotation budget, 4 to 30 seconds. More effort means broader repeated sweeps; waiting for new detector frames adds time."
                    },
                    "initial_direction": {
                        "type": "string",
                        "description": "Initial sweep direction: learned (default), left, or right. Learned uses the last image bearing and observed response to prior turn commands."
                    }
                },
                "required": ["target"]
            },
            handler=self.search_for_target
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

    def drive_toward_target(
        self, target, stop_area_ratio=None, maintain_target=False,
        search_effort_seconds=SEARCH_ACTIVE_BUDGET,
        initial_search_direction="learned"
    ):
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
            stop_area_ratio=stop_area_ratio,
            search_budget_seconds=search_effort_seconds,
            initial_search_direction=initial_search_direction
        )

    def search_for_target(
        self, target, search_effort_seconds=SEARCH_ACTIVE_BUDGET,
        initial_direction="learned"
    ):
        return self.controller.navigate(
            target=target,
            behavior="search",
            search_budget_seconds=search_effort_seconds,
            initial_search_direction=initial_direction
        )

    def get_status(self):
        return self.controller.get_status()

    def stop(self):
        return self.controller.stop()


def register_navigation_tools(registry, perception, movement):
    return NavigationTools(registry, perception, movement)
