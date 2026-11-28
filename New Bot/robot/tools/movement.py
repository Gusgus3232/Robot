import asyncio
import threading

MAX_DURATION = 10.0

# Manual commands take ownership from autonomous navigation. Navigation
# cannot take the motors back until it is explicitly restarted.
MOTION_PRIORITY = {
    "navigation": 10,
    "manual": 20,
}


class MovementTools:
    """Single serialized authority for all commands sent to the drive."""

    def __init__(self, registry, drive):
        self.drive = drive
        self.loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self.thread = threading.Thread(
            target=self._run_loop,
            name="robot-motion-loop",
            daemon=True
        )
        self.thread.start()
        if not self._loop_ready.wait(timeout=5):
            raise RuntimeError("Motor command loop failed to start.")

        self._motion_task = None
        self._owner = None
        self._priority = 0
        self._sequence_task = None

        self._run(self.drive.connect())
        self._register_tools(registry)

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self._loop_ready.set()
        self.loop.run_forever()

    def _run(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        return future.result()

    def _register_tools(self, registry):
        registry.register(
            name="run_movement_sequence",
            description=(
                "Execute an ordered sequence of timed movement steps. Use this "
                "for requests containing multiple movements, such as forward, "
                "turn left, then reverse. Each step starts only after the "
                "previous step duration has elapsed. Include a duration for "
                "every step. The sequence stops the motors when complete."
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
                "Set robot movement. Linear: -1 to 1, positive forward. "
                "Angular: -1 to 1, positive left. Optional duration is "
                "in seconds. Without duration, movement continues until "
                "another movement command or stop_robot."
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
            description="Immediately stop all robot movement, including autonomous movement.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop
        )
        registry.register(
            name="get_motor_status",
            description="Check the BLE motor connection and current movement owner.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status
        )

    async def _replace_motion(self, linear, angular, duration, owner):
        current_task = asyncio.current_task()
        priority = MOTION_PRIORITY.get(owner)
        if priority is None:
            raise ValueError(f"Unknown movement owner: {owner}")

        if self._owner is not None and priority < self._priority:
            return False

        if self._sequence_task is not None and current_task is not self._sequence_task:
            self._sequence_task.cancel()
            self._sequence_task = None

        old_task = self._motion_task
        if old_task is not None and not old_task.done():
            old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)

        if duration is not None and duration <= 0:
            await self.drive.stop()
            self._motion_task = None
            self._owner = None
            self._priority = 0
            return True

        self._owner = owner
        self._priority = priority

        # Do not report a command as accepted until BLE has actually
        # accepted the motor write. The Arduino holds the output afterward.
        try:
            await self.drive.move(linear, angular)
        except Exception:
            self._owner = None
            self._priority = 0
            try:
                await self.drive.stop()
            except Exception as stop_error:
                print(f"[MOTOR] Stop after failed command also failed: {stop_error}")
            raise

        self._motion_task = asyncio.create_task(
            self._motion_loop(duration, owner)
        )
        print(
            f"[MOTOR] START owner={owner} linear={linear:.2f} "
            f"angular={angular:.2f} duration={duration}"
        )
        return True

    async def _motion_loop(self, duration, owner):
        current_task = asyncio.current_task()
        try:
            if duration is None:
                await asyncio.Future()
            else:
                await asyncio.sleep(duration)
                if self._motion_task is current_task:
                    await self.drive.stop()
                    self._motion_task = None
                    self._owner = None
                    self._priority = 0
        except asyncio.CancelledError:
            raise
        except Exception as error:
            print(f"[MOTOR] Movement error for {owner}: {error}")
            if self._motion_task is current_task:
                self._motion_task = None
                self._owner = None
                self._priority = 0
                try:
                    await self.drive.stop()
                except Exception as stop_error:
                    print(f"[MOTOR] Stop after failure also failed: {stop_error}")

    async def _sequence_runner(self, steps):
        try:
            for index, step in enumerate(steps, start=1):
                accepted = await self._replace_motion(
                    step["linear"], step["angular"], step["duration"], "manual"
                )
                if not accepted:
                    return {"success": False, "completed_steps": index - 1,
                            "status": "Sequence interrupted by another motion owner."}
                await asyncio.sleep(step["duration"])
            await self._stop_motion(owner="manual")
            return {"success": True, "completed_steps": len(steps),
                    "status": "Movement sequence completed and motors stopped."}
        finally:
            if self._sequence_task is asyncio.current_task():
                self._sequence_task = None

    def run_sequence(self, steps):
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a non-empty list.")
        normalized = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index + 1} must be an object.")
            duration = float(step["duration"])
            if duration <= 0 or duration > MAX_DURATION:
                raise ValueError(f"Step {index + 1} duration must be between 0 and {MAX_DURATION} seconds.")
            normalized.append({
                "linear": max(-1.0, min(1.0, float(step["linear"]))),
                "angular": max(-1.0, min(1.0, float(step["angular"]))),
                "duration": duration
            })
        async def execute():
            task = asyncio.create_task(self._sequence_runner(normalized))
            self._sequence_task = task
            return await task
        return self._run(execute())

    def move(self, linear, angular, duration=None, owner="manual"):
        linear = max(-1.0, min(1.0, float(linear)))
        angular = max(-1.0, min(1.0, float(angular)))
        if duration is not None:
            duration = max(0.0, min(MAX_DURATION, float(duration)))

        accepted = self._run(
            self._replace_motion(linear, angular, duration, owner)
        )
        return {
            "success": accepted,
            "accepted": accepted,
            "owner": owner if accepted else self._owner,
            "linear": linear,
            "angular": angular,
            "duration": duration,
            "status": (
                "Movement command accepted."
                if accepted else
                f"Command rejected; {self._owner} currently owns the motors."
            )
        }

    async def _stop_motion(self, owner=None, force=False):
        if not force and owner is not None and self._owner != owner:
            return False

        sequence_task = self._sequence_task
        if sequence_task is not None and sequence_task is not asyncio.current_task():
            sequence_task.cancel()
            self._sequence_task = None

        old_task = self._motion_task
        if old_task is not None and not old_task.done():
            old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)

        self._motion_task = None
        self._owner = None
        self._priority = 0
        await self.drive.stop()
        return True

    def stop(self, owner=None):
        # owner=None is the user-facing emergency/explicit stop and always
        # interrupts whichever behavior currently controls the motors.
        stopped = self._run(self._stop_motion(owner=owner))
        if stopped:
            print("[MOTOR] STOP")
        return {
            "success": stopped,
            "stopped": stopped,
            "status": "Motors stopped." if stopped else
                f"Stop ignored; {self._owner} owns the motors."
        }

    def get_status(self):
        connected = (
            self.drive.client is not None
            and self.drive.client.is_connected
        )
        return {
            "connected": connected,
            "status": "connected" if connected else "disconnected",
            "movement_owner": self._owner
        }

    def shutdown(self):
        if self.loop.is_running():
            try:
                self._run(self._stop_motion(force=True))
                self._run(self.drive.disconnect())
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=3)
