import threading
import time

from perception.spatial import SpatialWorldModel, box_iou


OBSTACLE_QUERY = (
    "chair, table, couch, sofa, person, box, cabinet, "
    "furniture, obstacle, wall, door"
)

OBSERVATION_DELAY = 0.15
NAVIGATION_PULSE_SECONDS = 0.35
TARGET_LOST_GRACE = 1.0


class NavigationController:
    """Visual target approach and follow behaviors, isolated from motor control."""

    def __init__(
        self,
        perception,
        movement,
        close_area=0.12,
        follow_area=0.08,
        center_tolerance=0.15,
        max_steps=None
    ):
        self.perception = perception
        self.movement = movement
        self.world = SpatialWorldModel()
        self.close_area = float(close_area)
        self.follow_area = float(follow_area)
        self.center_tolerance = float(center_tolerance)
        self.max_steps = max_steps

        self._active = threading.Event()
        self._cancel = threading.Event()
        self._motion_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._worker = None
        self._last_command = None
        self._status = {
            "active": False,
            "behavior": "idle",
            "target": None,
            "state": "idle",
            "message": "No visual navigation task is active."
        }

    def _set_status(self, **values):
        with self._state_lock:
            self._status.update(values)

    def get_status(self):
        with self._state_lock:
            return dict(self._status)

    def _inspect(self, query):
        result = self.perception.inspect_visual_input(query)
        return result.get("detections", [])

    def _get_frame_dimensions(self):
        observation = self.perception.get_observation()
        if observation is None or observation.get("image") is None:
            return None, None
        height, width = observation["image"].shape[:2]
        return width, height

    def _command_move(self, linear, angular):
        command = (float(linear), float(angular))
        with self._motion_lock:
            if self._cancel.is_set():
                return False
            # Bound each movement burst because visual inference can take
            # seconds. The motor controller stops the pulse while the next
            # camera observation is processed.
            self.movement.move(
                linear=command[0],
                angular=command[1],
                duration=NAVIGATION_PULSE_SECONDS
            )
            self._last_command = command
            print(
                f"[NAV] Movement command: "
                f"linear={command[0]:.2f}, angular={command[1]:.2f}"
            )
            return True

    def _stop_motion(self, force=False):
        with self._motion_lock:
            if self._last_command is None and not force:
                return
            self.movement.stop()
            self._last_command = None
            print("[NAV] Motors stopped.")

    @staticmethod
    def _obstacle_in_path(obstacle):
        x1, y1, x2, y2 = obstacle["box"]
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return (
            0.25 <= center_x <= 0.75
            and y2 >= 0.55
            and obstacle["area_ratio"] >= 0.015
            and center_y >= 0.55
        )

    @staticmethod
    def _select_target(targets, previous_box):
        if not targets:
            return None
        if previous_box is None:
            return max(targets, key=lambda obj: obj["area_ratio"])
        # Prefer the same physical instance across frames, rather than
        # jumping to a larger object of the same requested category.
        return max(
            targets,
            key=lambda obj: (
                box_iou(previous_box, obj["box"]),
                obj["confidence"],
                obj["area_ratio"]
            )
        )

    def _turn_toward_target(self, target, turn_speed):
        error = target["center"][0] - 0.5
        if abs(error) <= self.center_tolerance:
            return False
        angular = -turn_speed if error > 0 else turn_speed
        self._command_move(linear=0.0, angular=angular)
        return True

    def navigate(self, target, behavior="approach", max_steps=None):
        target = str(target).strip()
        behavior = str(behavior).strip().lower()
        if not target:
            return {"success": False, "message": "Navigation target is empty."}
        if behavior not in ("approach", "follow"):
            return {"success": False, "message": "Behavior must be approach or follow."}
        if self._active.is_set():
            return {
                "success": False,
                "message": "A visual navigation task is already active. Stop it before starting another."
            }

        self._cancel.clear()
        self._active.set()
        self._set_status(
            active=True,
            behavior=behavior,
            target=target,
            state="starting",
            message=f"{behavior.title()}ing {target}."
        )
        self._worker = threading.Thread(
            target=self._navigation_worker,
            args=(target, behavior, max_steps),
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

    def _navigation_worker(self, target, behavior, max_steps):
        try:
            self._navigation_loop(target, behavior, max_steps)
        except Exception as error:
            print(f"[NAV] Navigation error: {error}")
            self._set_status(state="error", message=str(error))
        finally:
            self._stop_motion(force=True)
            self._active.clear()
            status = self.get_status()
            final_state = status.get("state")
            if final_state not in ("arrived", "stopped", "target_lost", "blocked", "error"):
                final_state = "completed"
            self._set_status(active=False, state=final_state)
            print(f"[NAV] {behavior.title()} task ended: {final_state}.")

    def _navigation_loop(self, target, behavior, max_steps):
        width, height = self._get_frame_dimensions()
        if not width or not height:
            self._set_status(state="error", message="Camera frame unavailable.")
            return

        step_limit = max_steps if max_steps is not None else self.max_steps
        if step_limit is not None:
            step_limit = max(1, min(int(step_limit), 10000))

        previous_box = None
        step = 0
        target_lost_since = None
        linear_speed = 0.30 if behavior == "follow" else 0.40
        turn_speed = 0.30 if behavior == "follow" else 0.35
        desired_area = self.follow_area if behavior == "follow" else self.close_area

        print(f"[NAV] {behavior.title()} target: {target}")
        self._stop_motion(force=True)
        self._set_status(state="tracking", message=f"Searching for {target}.")

        while not self._cancel.is_set():
            if step_limit is not None and step >= step_limit:
                self._stop_motion()
                self._set_status(state="limit_reached", message="Navigation step limit reached.")
                return
            step += 1

            target_detections = self._inspect(target)
            if self._cancel.is_set():
                break

            if not target_detections:
                # Stop immediately on a missed detection; never keep driving
                # using a stale steering command while waiting for reacquisition.
                self._stop_motion()
                if target_lost_since is None:
                    target_lost_since = time.monotonic()
                    self._set_status(state="target_lost", message=f"Target {target} is not currently visible.")
                    print("[NAV] Target not detected; holding position.")
                if time.monotonic() - target_lost_since >= TARGET_LOST_GRACE:
                    self._set_status(
                        state="target_lost",
                        message=f"Lost {target}. Motors remain stopped."
                    )
                    if behavior == "approach":
                        return
                time.sleep(OBSERVATION_DELAY)
                continue

            target_lost_since = None
            obstacle_detections = self._inspect(OBSTACLE_QUERY)
            if self._cancel.is_set():
                break

            visible_objects = self.world.update(
                target_detections, obstacle_detections, width, height
            )
            targets = [obj for obj in visible_objects if obj["role"] == "target"]
            obstacles = [obj for obj in visible_objects if obj["role"] == "obstacle"]
            target_object = self._select_target(targets, previous_box)

            if target_object is None:
                self._stop_motion()
                self._set_status(state="target_lost", message=f"Could not reacquire {target}.")
                time.sleep(OBSERVATION_DELAY)
                continue

            previous_box = list(target_object["box"])
            area = target_object["area_ratio"]
            center_x = target_object["center"][0]
            self._set_status(
                state="tracking",
                message=f"Tracking {target}.",
                target_area=round(area, 4),
                target_horizontal=round(center_x, 3)
            )
            print(f"[NAV] {target}: area={area:.3f}, x={center_x:.2f}")

            # A visible obstacle in the robot's forward image corridor is a
            # hard stop. Monocular detections are not reliable enough to
            # justify speculative obstacle-avoidance turns.
            path_obstacles = [
                obstacle for obstacle in obstacles
                if not box_iou(obstacle["box"], target_object["box"]) > 0.30
                and self._obstacle_in_path(obstacle)
            ]
            if path_obstacles:
                self._stop_motion()
                self._set_status(
                    state="blocked",
                    message="An obstacle is visible in the forward path. Motors remain stopped."
                )
                print("[NAV] Forward path blocked; holding position.")
                time.sleep(0.5)
                continue

            if self._turn_toward_target(target_object, turn_speed):
                time.sleep(OBSERVATION_DELAY)
                continue

            if behavior == "approach" and area >= desired_area:
                self._stop_motion()
                self._set_status(
                    state="arrived",
                    message=f"Reached a visually close approach to {target}."
                )
                print("[NAV] Target reached; stopping.")
                return

            # Follow maintains a small visual buffer. Approach keeps moving
            # until the target reaches the configured close-area threshold.
            if behavior == "follow" and area >= desired_area:
                self._stop_motion()
            else:
                self._command_move(linear=linear_speed, angular=0.0)

            time.sleep(OBSERVATION_DELAY)

        self._stop_motion()
        if self.get_status().get("state") not in ("stopped", "error"):
            self._set_status(state="stopped", message="Visual navigation stopped.")

    def stop(self):
        print("[NAV] Stop requested.")
        self._cancel.set()
        self._stop_motion(force=True)
        self._set_status(state="stopped", message="Visual navigation stop requested.")
        return {"success": True, "message": "Visual navigation stop requested."}
