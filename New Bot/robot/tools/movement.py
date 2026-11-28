import asyncio
import threading

from robot.core.motion import MotionController


class MovementTools:
    """Synchronous tool boundary for the asynchronous motion controller."""

    def __init__(self, registry, drive, controller=None):
        self.drive = drive
        self.controller = controller or MotionController(drive)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run_loop, name="robot-motion-loop", daemon=True
        )
        self._closed = False
        self._lifecycle_lock = threading.Lock()
        self.thread.start()
        try:
            self._run(self.controller.connect())
            self._register_tools(registry)
        except Exception:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=3)
            raise

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _run(self, coroutine):
        if self._closed or not self.loop.is_running():
            if hasattr(coroutine, "close"):
                coroutine.close()
            raise RuntimeError("Movement controller is not running.")
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        return future.result()

    def _register_tools(self, registry):
        registry.register(
            name="move_robot",
            description=(
                "Execute one physical movement command. Positive linear moves "
                "forward, negative linear reverses. Positive angular turns left "
                "in place when linear is zero; negative angular turns right. "
                "Duration is optional; if supplied it must be greater than zero. "
                "Use stop_robot to stop continuous movement."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "linear": {"type": "number", "minimum": -1, "maximum": 1},
                    "angular": {"type": "number", "minimum": -1, "maximum": 1},
                    "duration": {
                        "type": "number", "exclusiveMinimum": 0,
                        "description": "Optional duration in seconds with no fixed 10-second limit; omit for continuous movement."
                    }
                },
                "required": ["linear", "angular"]
            },
            handler=self.move
        )
        registry.register(
            name="execute_movement_sequence",
            description=(
                "Execute a strict ordered list of movement steps asynchronously. "
                "Every step requires linear, angular, and positive duration in "
                "seconds. The next step starts only after the previous duration. "
                "A new movement command or stop_robot replaces/cancels the sequence."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": (
                            "Ordered movement steps. Each object has linear "
                            "(-1..1), angular (-1..1), and a finite positive duration in seconds."
                        ),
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
            handler=self.execute_sequence
        )
        registry.register(
            name="stop_robot",
            description="Immediately stop motor output and cancel any active timed movement or sequence.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop
        )
        registry.register(
            name="get_motor_status",
            description=(
                "Read motion task state and firmware-reported motor output. "
                "Firmware output is commanded power, not measured wheel motion."
            ),
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status
        )

    def move(self, linear, angular, duration=None):
        result = self._run(self.controller.move(linear, angular, duration))
        return {
            "success": True,
            **result,
            "status": "Command accepted by firmware; wheel movement is not independently measured."
        }

    def execute_sequence(self, steps):
        result = self._run(self.controller.execute_sequence(steps))
        return {
            **result,
            "status": "Sequence queued. Use get_motor_status to inspect progress."
        }

    def stop(self):
        result = self._run(self.controller.stop())
        return {"success": True, **result}

    def get_status(self):
        return self._run(self.controller.get_status())

    def shutdown(self):
        with self._lifecycle_lock:
            if self._closed:
                return
            try:
                self._run(self.controller.shutdown())
            finally:
                self._closed = True
                if self.loop.is_running():
                    self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=3)
                if not self.thread.is_alive():
                    self.loop.close()
