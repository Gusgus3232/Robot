
import threading
import time

from perception.spatial import SpatialWorldModel, box_iou


OBSTACLE_QUERY = (
    "chair, table, couch, sofa, person, box, cabinet, "
    "furniture, obstacle, wall, door"
)

OBSERVATION_DELAY = 0.15
TARGET_LOST_GRACE = 1.0


class NavigationController:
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

        # Remember the last command so we don't repeatedly
        # restart the same motor movement.
        self._last_command = None

    def _inspect(self, query):
        result = self.perception.inspect_visual_input(query)
        return result.get("detections", [])

    def _get_frame_dimensions(self):
        observation = self.perception.get_observation()

        if observation is None:
            return None, None

        image = observation["image"]

        if image is None:
            return None, None

        height, width = image.shape[:2]
        return width, height

    def _command_move(self, linear, angular):
        command = (float(linear), float(angular))

        with self._motion_lock:
            if self._cancel.is_set():
                return False

            # Do not resend an unchanged movement command.
            if command == self._last_command:
                return True

            self.movement.move(
                linear=command[0],
                angular=command[1]
            )

            self._last_command = command

            print(
                f"[NAV] Movement command: "
                f"linear={command[0]:.2f}, "
                f"angular={command[1]:.2f}"
            )

            return True

    def _stop_motion(self, force=False):
        with self._motion_lock:
            # Avoid repeatedly sending STOP when already stopped.
            if self._last_command is None and not force:
                return

            self.movement.stop()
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

        print(
            f"[NAV] Reorienting toward target. "
            f"Error: {error:.2f}"
        )

        self._command_move(
            linear=0,
            angular=angular
        )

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

        self._command_move(
            linear=0,
            angular=angular
        )

    def navigate(self, target, max_steps=None):
        target = str(target).strip()

        if not target:
            return {
                "success": False,
                "message": "Navigation target is empty."
            }

        if self._active.is_set():
            return {
                "success": False,
                "message": "Navigation is already active."
            }

        self._cancel.clear()
        self._active.set()

        self._worker = threading.Thread(
            target=self._navigation_worker,
            args=(target, max_steps),
            daemon=True
        )

        self._worker.start()

        return {
            "success": True,
            "status": "Navigation started.",
            "target": target
        }

    def _navigation_worker(self, target, max_steps):
        try:
            self._navigation_loop(target, max_steps)

        except Exception as error:
            print(f"[NAV] Navigation error: {error}")

        finally:
            self._stop_motion()
            self._active.clear()
            print("[NAV] Navigation ended.")

    def _navigation_loop(self, target, max_steps):
        width, height = self._get_frame_dimensions()

        if not width or not height:
            print("[NAV] Camera unavailable.")
            return

        step_limit = (
            max_steps
            if max_steps is not None
            else self.max_steps
        )

        if step_limit is not None:
            step_limit = max(1, min(int(step_limit), 10000))

        avoidance_count = 0
        step = 0
        target_lost_since = None

        print(f"[NAV] Following target: {target}")

        # Ensure motors begin in a known stopped state.
        self._stop_motion(force=True)

        while not self._cancel.is_set():
            if step_limit is not None and step >= step_limit:
                print("[NAV] Step limit reached.")
                return

            step += 1

            target_detections = self._inspect(target)

            if self._cancel.is_set():
                break

            # Give temporary detection failures a grace period.
            if not target_detections:
                if target_lost_since is None:
                    target_lost_since = time.monotonic()
                    print("[NAV] Target temporarily lost.")

                lost_duration = time.monotonic() - target_lost_since

                if lost_duration >= TARGET_LOST_GRACE:
                    print("[NAV] Target lost. Pausing movement.")
                    self._stop_motion()

                time.sleep(OBSERVATION_DELAY)
                continue

            target_lost_since = None

            obstacle_detections = self._inspect(OBSTACLE_QUERY)

            if self._cancel.is_set():
                break

            visible_objects = self.world.update(
                target_detections,
                obstacle_detections,
                width,
                height
            )

            targets = [
                obj for obj in visible_objects
                if obj["role"] == "target"
            ]

            obstacles = [
                obj for obj in visible_objects
                if obj["role"] == "obstacle"
            ]

            if not targets:
                if target_lost_since is None:
                    target_lost_since = time.monotonic()

                if time.monotonic() - target_lost_since >= TARGET_LOST_GRACE:
                    self._stop_motion()

                time.sleep(OBSERVATION_DELAY)
                continue

            target_object = max(
                targets,
                key=lambda obj: obj["area_ratio"]
            )

            area = target_object["area_ratio"]
            center_x = target_object["center"][0]

            print(
                f"[NAV] Target area: {area:.3f}, "
                f"horizontal position: {center_x:.2f}"
            )

            # Close enough: hold position but keep tracking.
            if area >= self.close_area:
                print("[NAV] Target close. Holding position.")
                self._stop_motion()
                time.sleep(OBSERVATION_DELAY)
                continue

            path_obstacles = [
                obstacle for obstacle in obstacles
                if not self._is_target_overlap(
                    obstacle,
                    target_object
                )
                and self._obstacle_in_path(obstacle)
            ]

            if path_obstacles:
                avoidance_count += 1

                if avoidance_count > 4:
                    print("[NAV] Path blocked. Holding position.")
                    self._stop_motion()
                    avoidance_count = 0
                    time.sleep(0.5)
                    continue

                obstacle = max(
                    path_obstacles,
                    key=lambda obj: obj["area_ratio"]
                )

                self._avoid_obstacle(
                    obstacle,
                    target_object
                )

                time.sleep(OBSERVATION_DELAY)
                continue

            avoidance_count = 0

            if self._turn_toward_target(target_object):
                time.sleep(OBSERVATION_DELAY)
                continue

            # This command is sent only when the desired
            # movement changes, not on every observation.
            self._command_move(
                linear=1.0,
                angular=0.0
            )

            time.sleep(OBSERVATION_DELAY)

    def stop(self):
        print("[NAV] Stop requested.")

        self._cancel.set()
        self._stop_motion()

        return {
            "success": True,
            "message": "Navigation stop requested."
        }
