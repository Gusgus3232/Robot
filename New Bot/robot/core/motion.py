import asyncio

from robot.hardware.drive import DriveInterface


MOTION_PRIORITY = {
    "navigation": 10,
    "manual": 20,
}


class MotionController:
    """Single serialized authority for motor commands.

    This first-stage controller handles direct and timed motion. Sequence
    execution and application/tool integration are deliberately added in
    later stages.
    """

    def __init__(self, drive: DriveInterface, max_duration=10.0):
        self.drive = drive
        self.max_duration = float(max_duration)
        self._lock = asyncio.Lock()
        self._timer_task = None
        self._generation = 0
        self._owner = None
        self._linear = 0.0
        self._angular = 0.0
        self._last_error = None

    async def connect(self):
        await self.drive.connect()

    @staticmethod
    def _clamp(value):
        return max(-1.0, min(1.0, float(value)))

    async def _cancel_timer_locked(self):
        task = self._timer_task
        self._timer_task = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _clear_motion_state(self):
        self._owner = None
        self._linear = 0.0
        self._angular = 0.0

    async def move(self, linear, angular, duration=None, owner="manual"):
        """Set motor output once; firmware holds it until STOP or replacement."""
        if owner not in MOTION_PRIORITY:
            raise ValueError(f"Unknown motion owner: {owner}")

        linear = self._clamp(linear)
        angular = self._clamp(angular)

        if duration is not None:
            duration = float(duration)
            if duration < 0 or duration > self.max_duration:
                raise ValueError(
                    f"duration must be between 0 and {self.max_duration} seconds"
                )

        async with self._lock:
            active_priority = MOTION_PRIORITY.get(self._owner, 0)
            if active_priority > MOTION_PRIORITY[owner]:
                return {
                    "success": False,
                    "accepted": False,
                    "owner": self._owner,
                    "status": "A higher-priority controller owns the motors.",
                }

            await self._cancel_timer_locked()

            if duration == 0 or (linear == 0 and angular == 0):
                await self.drive.stop()
                self._generation += 1
                self._clear_motion_state()
                return {
                    "success": True,
                    "accepted": True,
                    "owner": None,
                    "status": "Motors stopped.",
                }

            try:
                # One BLE DRIVE command is sufficient: the Arduino firmware
                # maintains this output until another command or STOP arrives.
                await self.drive.move(linear, angular)
            except Exception as error:
                self._last_error = str(error)
                self._generation += 1
                self._clear_motion_state()
                try:
                    await self.drive.stop()
                except Exception as stop_error:
                    print(f"[MOTION] Emergency stop after command failure failed: {stop_error}")
                raise

            self._generation += 1
            generation = self._generation
            self._owner = owner
            self._linear = linear
            self._angular = angular
            self._last_error = None

            if duration is not None:
                self._timer_task = asyncio.create_task(
                    self._stop_after(generation, duration)
                )

            print(
                f"[MOTION] START owner={owner} linear={linear:.2f} "
                f"angular={angular:.2f} duration={duration}"
            )
            return {
                "success": True,
                "accepted": True,
                "owner": owner,
                "linear": linear,
                "angular": angular,
                "duration": duration,
                "status": "Movement command accepted.",
            }

    async def _stop_after(self, generation, duration):
        try:
            await asyncio.sleep(duration)
            async with self._lock:
                if generation != self._generation:
                    return
                await self.drive.stop()
                self._generation += 1
                self._timer_task = None
                self._clear_motion_state()
                print("[MOTION] Timed movement complete; motors stopped.")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._last_error = str(error)
            print(f"[MOTION] Timed stop failed: {error}")
            async with self._lock:
                if generation == self._generation:
                    self._timer_task = None
                    self._clear_motion_state()

    async def stop(self, owner=None):
        """Stop immediately; owner=None is an unconditional explicit stop."""
        async with self._lock:
            if owner is not None and self._owner != owner:
                return {
                    "success": False,
                    "stopped": False,
                    "owner": self._owner,
                    "status": "Stop ignored because the caller does not own the motors.",
                }

            await self._cancel_timer_locked()
            await self.drive.stop()
            self._generation += 1
            self._clear_motion_state()
            print("[MOTION] STOP")
            return {
                "success": True,
                "stopped": True,
                "status": "Motors stopped.",
            }

    async def status(self):
        client = getattr(self.drive, "client", None)
        connected = bool(client is not None and client.is_connected)
        return {
            "connected": connected,
            "status": "connected" if connected else "disconnected",
            "movement_owner": self._owner,
            "linear": self._linear,
            "angular": self._angular,
            "last_error": self._last_error,
        }

    async def shutdown(self):
        try:
            await self.stop()
        finally:
            await self.drive.disconnect()
