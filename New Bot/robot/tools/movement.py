import asyncio
import threading

from robot.core.motion import MotionController


class MovementTools:
    """Synchronous tool boundary for the shared asynchronous motion controller."""

    def __init__(self, registry, drive, controller=None):
        self.drive = drive
        self.controller = controller or MotionController(drive)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run_loop,
            name="robot-motion-loop",
            daemon=True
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
                "PHYSICAL ACTION TOOL: You MUST call this tool whenever "
                "the user asks the robot to move, drive, go, travel, turn, "
                "or rotate. Examples: 'drive forward for 4 seconds', "
                "'move backward', 'turn left'. Do not merely describe the "
                "action in text. Linear: -1 to 1, positive forward. "
                "Angular: -1 to 1, positive left. Set duration in seconds "
                "when the user specifies a time. Without duration, movement "
                "continues until replaced by another command or stop_robot."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "linear": {"type": "number"},
                    "angular": {"type": "number"},
                    "duration": {
                        "type": "number",
                        "description": "Optional movement duration in seconds."
                    }
                },
                "required": ["linear", "angular"]
            },
            handler=self.move
        )

        registry.register(
            name="stop_robot",
            description="Immediately stop the robot and cancel any timed movement.",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            handler=self.stop
        )

        registry.register(
            name="get_motor_status",
            description="Check the BLE motor connection.",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            handler=self.get_status
        )

    def move(self, linear, angular, duration=None):
        result = self._run(
            self.controller.move(linear, angular, duration)
        )
        return {
            "success": True,
            **result,
            "status": (
                "Timed movement started."
                if duration is not None
                else "Continuous movement started."
            )
        }

    def stop(self):
        self._run(self.controller.stop())
        return {"success": True, "status": "Motors stopped."}

    def get_status(self):
        client = self.drive.client
        connected = client is not None and client.is_connected
        return {
            "connected": connected,
            "status": "connected" if connected else "disconnected"
        }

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
