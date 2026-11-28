import threading
import time

from perception.spatial import SpatialWorldModel, box_iou


OBSTACLE_QUERY = (
    "chair, table, couch, sofa, person, box, cabinet, "
    "furniture, obstacle, wall, door"
)

OBSERVATION_DELAY = 0.15
NAV_LINEAR_SPEED = 0.30
NAV_TURN_SPEED = 0.35
TARGET_LOST_GRACE = 1.0


class NavigationController:
    """Visual navigation client; it never talks to the BLE drive directly."""

    def __init__(
        self,
        perception,
        movement,
        close_area=0.12,
        center_tolerance=0.15,
        max_steps=None
    ):
        self.perception = perception
        self.movement = movement
        self.world = SpatialWorldModel()
        self.close_area = close_area
        self.center_tolerance = center_tolerance
        self.max_steps = max_steps
        self._active = threading.Event()
        self._cancel = threading.Event()
        self._motion_lock = threading.Lock()
        self._worker = None
        self._last_command = None
        self._status = "idle"
        self._last_error = None
        self._target = None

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
            if command == self._last_command:
                return True

            result = self.movement.move(
                linear=command[0],
                angular=command[1],
                owner="navigation"
            )
            if not result.get("accepted", result.get("success", False)):
                self._status = "manual_override"
                self._cancel.set()
                print("[NAV] Manual control owns the motors; navigation yielding.")
                return False

            self._last_command = command
            print(
                f"[NAV] Movement command: linear={command[0]:.2f}, "
                f"angular={command[1]:.2f}"
            )
            return True

    def _stop_motion(self, force=False):
        with self._motion_lock:
            if self._last_command is None and not force:
                return
            result = self.movement.stop(owner="navigation")
            if result.get("stopped"):
                self._last_command = None
                print("[NAV] Motors stopped.")

    def _is_target_overlap(self, obstacle, target):
        a = obstacle.get("box")
        b = target.get("box")
        if not a or not b:
            return False
        return box_iou(a, b) > 0.30

    def _obstacle_in_path(self, obstacle):
        x1, y1, x2, y2 = obstacle["box"]
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return (
            0.25 <= center_x <= 0.75
            and y2 >= 0.55
            and obstacle["area_ratio"] >= 0.015
            and center_y >= 0.55
        )

    def _turn_toward_target(self, target):
        error = target["center"][0] - 0.5
        if abs(error) <= self.center_tolerance:
            return False
        angular = -1.0 if error > 0 else 1.0
        print(f"[NAV] Reorienting toward target. Error: {error:.2f}")
        self._command_move(0, angular * NAV_TURN_SPEED)
        return True

    def _avoid_obstacle(self, obstacle, target):
        obstacle_x = obstacle["center"][0]
        if obstacle_x < 0.43:
            angular = -1.0
        elif obstacle_x > 0.57:
            angular = 1.0
        elif target["center"][0] < 0.5:
            angular = 1.0
        else:
            angular = -1.0
        direction = "left" if angular > 0 else "right"
        print(f"[NAV] Obstacle detected. Turning {direction}.")
        self._command_move(0, angular * NAV_TURN_SPEED)

    def navigate(self, target, max_steps=None):
        target = str(target).strip()
        if not target:
            return {"success": False, "message": "Navigation target is empty."}
        if self._active.is_set():
            return {"success": False, "message": "Navigation is already active."}

        motor_status = self.movement.get_status()
        if motor_status.get("movement_owner") == "manual":
            return {
                "success": False,
                "status": "Manual movement currently owns the motors. Stop it before starting navigation."
            }

        observation = self.perception.get_observation()
        if observation is None:
            return {"success": False, "status": "Camera has no current frame."}

        self._cancel.clear()
        self._status = "starting"
        self._last_error = None
        self._target = target
        self._active.set()
        self._worker = threading.Thread(
            target=self._navigation_worker,
            args=(target, max_steps),
            name="robot-navigation",
            daemon=True
        )
        self._worker.start()
        return {"success": True, "status": "Navigation started.", "target": target}

    def _navigation_worker(self, target, max_steps):
        try:
            self._navigation_loop(target, max_steps)
        except Exception as error:
            self._last_error = str(error)
            self._status = "error"
            print(f"[NAV] Navigation error: {error}")
        finally:
            self._stop_motion()
            self._active.clear()
            if self._status not in ("error", "target_close", "stopped", "manual_override"):
                self._status = "stopped" if self._cancel.is_set() else "ended"
            print(f"[NAV] Navigation ended: {self._status}.")

    def _navigation_loop(self, target, max_steps):
        width, height = self._get_frame_dimensions()
        if not width or not height:
            self._status = "camera_unavailable"
            print("[NAV] Camera unavailable.")
            return

        step_limit = max_steps if max_steps is not None else self.max_steps
        if step_limit is not None:
            step_limit = max(1, min(int(step_limit), 10000))

        avoidance_count = 0
        step = 0
        target_lost_since = None
        self._status = "searching"
        print(f"[NAV] Following target: {target}")
        self._stop_motion(force=True)

        while not self._cancel.is_set():
            if step_limit is not None and step >= step_limit:
                print("[NAV] Step limit reached.")
                return
            step += 1
            target_detections = self._inspect(target)
            if self._cancel.is_set():
                break

            if not target_detections:
                if target_lost_since is None:
                    target_lost_since = time.monotonic()
                    self._status = "target_not_visible"
                    print("[NAV] Target temporarily lost.")
                if time.monotonic() - target_lost_since >= TARGET_LOST_GRACE:
                    print("[NAV] Target lost. Pausing movement.")
                    self._stop_motion()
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

            if not targets:
                if target_lost_since is None:
                    target_lost_since = time.monotonic()
                if time.monotonic() - target_lost_since >= TARGET_LOST_GRACE:
                    self._stop_motion()
                time.sleep(OBSERVATION_DELAY)
                continue

            target_object = max(targets, key=lambda obj: obj["area_ratio"])
            area = target_object["area_ratio"]
            center_x = target_object["center"][0]
            print(
                f"[NAV] Target area: {area:.3f}, "
                f"horizontal position: {center_x:.2f}"
            )

            if area >= self.close_area:
                self._status = "target_close"
                print("[NAV] Target close. Holding position and continuing to track.")
                self._stop_motion()
                time.sleep(OBSERVATION_DELAY)
                continue

            path_obstacles = [
                obstacle for obstacle in obstacles
                if not self._is_target_overlap(obstacle, target_object)
                and self._obstacle_in_path(obstacle)
            ]
            if path_obstacles:
                avoidance_count += 1
                if avoidance_count > 4:
                    self._status = "path_blocked"
                    print("[NAV] Path blocked. Holding position.")
                    self._stop_motion()
                    avoidance_count = 0
                    time.sleep(0.5)
                    continue
                obstacle = max(path_obstacles, key=lambda obj: obj["area_ratio"])
                self._status = "avoiding_obstacle"
                self._avoid_obstacle(obstacle, target_object)
                time.sleep(OBSERVATION_DELAY)
                continue

            avoidance_count = 0
            if self._turn_toward_target(target_object):
                self._status = "aligning"
                time.sleep(OBSERVATION_DELAY)
                continue

            self._status = "approaching"
            self._command_move(NAV_LINEAR_SPEED, 0.0)
            time.sleep(OBSERVATION_DELAY)

    def get_status(self):
        return {
            "active": self._active.is_set(),
            "status": self._status,
            "target": self._target,
            "last_error": self._last_error,
            "last_command": self._last_command
        }

    def stop(self):
        print("[NAV] Stop requested.")
        self._status = "stopped"
        self._cancel.set()
        self._stop_motion()
        return {"success": True, "message": "Navigation stop requested."}
