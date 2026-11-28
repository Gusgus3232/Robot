import asyncio
import math
import threading

from robot.core.motion import MotionController


MAX_DURATION = 10.0


class MovementTools:
    """Synchronous tool/navigation adapter for the async MotionController.

    All motor ownership, command serialization, timed stopping, and BLE
    error handling live in MotionController. This class only bridges the
    existing synchronous application interfaces to its event loop.
    """

    def __init__(self, registry, drive):
        self.drive = drive
        self.controller = MotionController(drive, max_duration=MAX_DURATION)

        self.loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self.thread = threading.Thread(
            target=self._run_loop,
            name="robot-motion-loop",
            daemon=True,
        )
        self.thread.start()

        if not self._loop_ready.wait(timeout=5):
            raise RuntimeError("Motor command loop failed to start.")

        self._sequence_task = None
        self._run(self.controller.connect())
        self._register_tools(registry)

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self._loop_ready.set()
        self.loop.run_forever()

    def _run(self, coroutine):
        if not self.loop.is_running():
            coroutine.close()
            raise RuntimeError("Motor command loop is not running.")
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        return future.result()

    def _register_tools(self, registry):
        registry.register(
            name="run_movement_sequence",
            description=(
                "Execute an ordered sequence of timed movement steps. Use this "
                "for requests containing multiple movements. Each step starts "
                "after the previous step duration has elapsed. Include a "
                "duration for every step. The sequence stops the motors when "
                "complete."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Ordered movement steps; each duration is in seconds.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "linear": {"type": "number"},
                                "angular": {"type": "number"},
                                "duration": {"type": "number"},
                            },
                            "required": ["linear", "angular", "duration"],
                        },
                    }
                },
                "required": ["steps"],
            },
            handler=self.run_sequence,
        )
        registry.register(
            name="move_robot",
            description=(
                "Set robot movement. Linear: -1 to 1, positive forward. "
                "Angular: -1 to 1, positive left. Optional duration is in "
                "seconds. Without duration, movement continues until another "
                "movement command or stop_robot."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "linear": {"type": "number"},
                    "angular": {"type": "number"},
                    "duration": {
                        "type": "number",
                        "description": "Optional movement duration in seconds.",
                    },
                },
                "required": ["linear", "angular"],
            },
            handler=self.move,
        )
        registry.register(
            name="stop_robot",
            description="Immediately stop all robot movement, including autonomous movement.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop,
        )
        registry.register(
            name="get_motor_status",
            description="Check the BLE motor connection and current movement owner.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status,
        )

    async def _cancel_sequence(self):
        task = self._sequence_task
        if task is None or task is asyncio.current_task():
            return
        self._sequence_task = None
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run_sequence(self, steps):
        try:
            for index, step in enumerate(steps, start=1):
                result = await self.controller.move(
                    step["linear"],
                    step["angular"],
                    duration=None,
                    owner="manual",
                )
                if not result.get("accepted", False):
                    return {
                        "success": False,
                        "completed_steps": index - 1,
                        "status": result.get("status", "Sequence rejected."),
                    }
                print(
                    f"[MOTION] SEQUENCE step={index}/{len(steps)} "
                    f"linear={step['linear']:.2f} angular={step['angular']:.2f} "
                    f"duration={step['duration']:.2f}"
                )
                await asyncio.sleep(step["duration"])

            await self.controller.stop(owner="manual")
            return {
                "success": True,
                "completed_steps": len(steps),
                "status": "Movement sequence completed and motors stopped.",
            }
        except asyncio.CancelledError:
            # A manual replacement or explicit stop cancels the sequence.
            # Stop its output before the replacing command is allowed through.
            await self.controller.stop(owner="manual")
            raise
        except Exception:
            await self.controller.stop(owner="manual")
            raise
        finally:
            if self._sequence_task is asyncio.current_task():
                self._sequence_task = None

    def run_sequence(self, steps):
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a non-empty list.")

        normalized = []
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index} must be an object.")
            try:
                linear = float(step["linear"])
                angular = float(step["angular"])
                duration = float(step["duration"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Step {index} requires numeric linear, angular, and duration values.") from error

            if not all(math.isfinite(value) for value in (linear, angular, duration)):
                raise ValueError(f"Step {index} values must be finite numbers.")
            if duration <= 0 or duration > MAX_DURATION:
                raise ValueError(
                    f"Step {index} duration must be greater than 0 and at most {MAX_DURATION} seconds."
                )

            normalized.append({
                "linear": max(-1.0, min(1.0, linear)),
                "angular": max(-1.0, min(1.0, angular)),
                "duration": duration,
            })

        async def execute():
            await self._cancel_sequence()
            task = asyncio.create_task(self._run_sequence(normalized))
            self._sequence_task = task
            return await task

        return self._run(execute())

    def move(self, linear, angular, duration=None, owner="manual"):
        linear = float(linear)
        angular = float(angular)
        if not math.isfinite(linear) or not math.isfinite(angular):
            raise ValueError("Movement values must be finite numbers.")

        linear = max(-1.0, min(1.0, linear))
        angular = max(-1.0, min(1.0, angular))

        if duration is not None:
            duration = float(duration)
            if not math.isfinite(duration) or duration < 0 or duration > MAX_DURATION:
                raise ValueError(
                    f"duration must be between 0 and {MAX_DURATION} seconds."
                )

        async def execute():
            # A new manual command takes over from a running manual sequence.
            # Navigation commands must not cancel a manual sequence.
            if owner == "manual":
                await self._cancel_sequence()
            return await self.controller.move(
                linear, angular, duration=duration, owner=owner
            )

        return self._run(execute())

    def stop(self, owner=None):
        async def execute():
            # A global/manual stop cancels a sequence. A navigation-owned stop
            # must not interrupt an active manual sequence.
            if owner in (None, "manual"):
                await self._cancel_sequence()
            return await self.controller.stop(owner=owner)

        result = self._run(execute())
        if result.get("stopped"):
            print("[MOTION] STOP")
        return result

    def get_status(self):
        return self._run(self.controller.status())

    def shutdown(self):
        if not self.loop.is_running():
            return
        try:
            self._run(self._shutdown())
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=3)

    async def _shutdown(self):
        await self._cancel_sequence()
        await self.controller.shutdown()
