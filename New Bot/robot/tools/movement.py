import asyncio
import math
import threading

from robot.core.motion import MAX_TIMED_DURATION, MotionController


class MovementTools:
    """Synchronous AI/navigation adapter for the single async motor controller."""

    def __init__(self, registry, drive):
        self.drive = drive
        self.loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self._closed = False
        self.controller = None

        self.thread = threading.Thread(
            target=self._run_loop,
            name="robot-motor-controller",
            daemon=True
        )
        self.thread.start()
        if not self._loop_ready.wait(timeout=5):
            raise RuntimeError("Motor controller event loop failed to start.")

        try:
            self._run(self._initialize())
        except Exception:
            self._closed = True
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
            raise
        self._register_tools(registry)

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self._loop_ready.set()
        self.loop.run_forever()

        pending = asyncio.all_tasks(self.loop)
        for task in pending:
            task.cancel()
        if pending:
            self.loop.run_until_complete(
                asyncio.gather(*pending, return_exceptions=True)
            )
        self.loop.close()

    async def _initialize(self):
        self.controller = MotionController(self.drive)
        await self.controller.connect()

    def _run(self, coroutine):
        if self._closed or not self.loop.is_running():
            raise RuntimeError("Motor controller is shut down.")
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        return future.result()

    def _register_tools(self, registry):
        registry.register(
            name="run_movement_sequence",
            description=(
                "Execute multiple movements in order. Use one call for a "
                "request such as spin for 4 seconds then drive forward for "
                "2 seconds. Each step requires linear, angular, and duration "
                "in seconds. The controller transitions directly between "
                "steps and stops after the final step."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered movement steps.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "linear": {"type": "number"},
                                "angular": {"type": "number"},
                                "duration": {"type": "number"}
                            },
                            "required": ["linear", "angular", "duration"]
                        }
                    }
                },
                "required": ["steps"]
            },
            handler=self.run_sequence
        )
        registry.register(
            name="move_robot",
            description=(
                "Control the robot's wheels. Linear ranges from -1 to 1 "
                "(negative reverse, positive forward). Angular ranges from "
                "-1 to 1 (negative right, positive left). Combine both for "
                "curved movement. Optional duration is in seconds. Without "
                "duration, movement continues until another movement command "
                "or stop_robot. Manual commands take control from navigation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "linear": {"type": "number"},
                    "angular": {"type": "number"},
                    "duration": {
                        "type": "number",
                        "description": "Optional duration in seconds, maximum 60."
                    }
                },
                "required": ["linear", "angular"]
            },
            handler=self.move
        )
        registry.register(
            name="stop_robot",
            description="Immediately stop all motors and cancel active movement sequences.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop
        )
        registry.register(
            name="get_motor_status",
            description="Report BLE connection, current motor command, and movement owner.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status
        )

    def move(self, linear, angular, duration=None, owner="manual"):
        result = self._run(
            self.controller.move(linear, angular, duration, owner)
        )
        return {
            "success": result["accepted"],
            **result
        }

    def run_sequence(self, steps):
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a non-empty list.")

        normalized = []
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index} must be an object.")
            try:
                raw_values = (step["linear"], step["angular"], step["duration"])
                if any(isinstance(value, bool) for value in raw_values):
                    raise ValueError("Boolean values are not valid movement numbers.")
                linear, angular, duration = map(float, raw_values)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Step {index} requires numeric linear, angular, and duration values."
                ) from error
            if not all(math.isfinite(value) for value in (linear, angular, duration)):
                raise ValueError(f"Step {index} values must be finite.")
            if duration <= 0 or duration > MAX_TIMED_DURATION:
                raise ValueError(
                    f"Step {index} duration must be between 0 and {MAX_TIMED_DURATION} seconds."
                )
            normalized.append({
                "linear": max(-1.0, min(1.0, linear)),
                "angular": max(-1.0, min(1.0, angular)),
                "duration": duration
            })

        return self._run(self.controller.run_sequence(normalized))

    def stop(self, owner=None):
        return self._run(self.controller.stop(owner))

    def get_status(self):
        return self._run(self.controller.get_status())

    def shutdown(self):
        if self._closed:
            return
        try:
            if self.controller is not None and self.loop.is_running():
                self._run(self.controller.shutdown())
        except Exception as error:
            print(f"[MOTOR] Shutdown warning: {error}")
        finally:
            self._closed = True
            if self.loop.is_running():
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=5)
