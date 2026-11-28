import asyncio
from typing import Optional

MOTION_PRIORITY = {
    "navigation": 10,
    "manual": 20,
}


class MotionController:
    """The single serialized authority for every motor command.

    Timed motion is owned by one deadline task. Movement sequences own their
    own timing and do not compete with a second per-step stop timer.
    """

    def __init__(self, drive, max_duration=10.0):
        self.drive = drive
        self.max_duration = float(max_duration)
        self._lock = asyncio.Lock()
        self._timer_task = None
        self._sequence_task = None
        self._owner = None
        self._priority = 0
        self._linear = 0.0
        self._angular = 0.0
        self._generation = 0
        self._last_error = None

    async def connect(self):
        await self.drive.connect()

    @staticmethod
    def _normalize(value):
        return max(-1.0, min(1.0, float(value)))

    async def _cancel_timer_locked(self):
        task = self._timer_task
        self._timer_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _cancel_sequence_locked(self):
        task = self._sequence_task
        if task is not None and task is not asyncio.current_task():
            self._sequence_task = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _clear_state(self):
        self._owner = None
        self._priority = 0
        self._linear = 0.0
        self._angular = 0.0

    async def move(self, linear, angular, duration: Optional[float] = None, owner="manual"):
        linear = self._normalize(linear)
        angular = self._normalize(angular)
        if owner not in MOTION_PRIORITY:
            raise ValueError(f"Unknown motion owner: {owner}")

        if duration is not None:
            duration = float(duration)
            if duration < 0 or duration > self.max_duration:
                raise ValueError(
                    f"duration must be between 0 and {self.max_duration} seconds"
                )

        async with self._lock:
            if self._owner is not None and MOTION_PRIORITY[owner] < self._priority:
                return False

            await self._cancel_sequence_locked()
            await self._cancel_timer_locked()

            # A zero vector is a stop, not a persistent DRIVE 0 0 state.
            if duration == 0 or (linear == 0 and angular == 0):
                await self.drive.stop()
                self._generation += 1
                self._clear_state()
                return True

            try:
                await self.drive.move(linear, angular)
            except Exception as error:
                self._last_error = str(error)
                self._clear_state()
                try:
                    await self.drive.stop()
                except Exception as stop_error:
                    print(f"[MOTION] Stop after failed drive command failed: {stop_error}")
                raise

            self._generation += 1
            generation = self._generation
            self._owner = owner
            self._priority = MOTION_PRIORITY[owner]
            self._linear = linear
            self._angular = angular
            self._last_error = None

            if duration is not None:
                self._timer_task = asyncio.create_task(
                    self._expire_motion(generation, duration)
                )

            print(
                f"[MOTION] owner={owner} linear={linear:.2f} "
                f"angular={angular:.2f} duration={duration}"
            )
            return True

    async def _expire_motion(self, generation, duration):
        try:
            await asyncio.sleep(duration)
            async with self._lock:
                if generation != self._generation:
                    return
                await self.drive.stop()
                self._generation += 1
                self._timer_task = None
                self._clear_state()
                print("[MOTION] Timed movement complete; motors stopped.")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._last_error = str(error)
            print(f"[MOTION] Timed stop failed: {error}")
            async with self._lock:
                if generation == self._generation:
                    self._timer_task = None
                    self._clear_state()

    async def run_sequence(self, steps):
        normalized = []
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index} must be an object.")
            try:
                linear = self._normalize(step["linear"])
                angular = self._normalize(step["angular"])
                duration = float(step["duration"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid movement step {index}: {error}") from error
            if duration <= 0 or duration > self.max_duration:
                raise ValueError(
                    f"Step {index} duration must be between 0 and {self.max_duration} seconds."
                )
            normalized.append({
                "linear": linear,
                "angular": angular,
                "duration": duration,
            })

        if not normalized:
            raise ValueError("A movement sequence must contain at least one step.")

        async with self._lock:
            await self._cancel_sequence_locked()
            await self._cancel_timer_locked()
            task = asyncio.create_task(self._run_sequence(normalized))
            self._sequence_task = task

        try:
            return await task
        except asyncio.CancelledError:
            return {
                "success": False,
                "completed_steps": 0,
                "status": "Movement sequence interrupted.",
            }

    async def _run_sequence(self, steps):
        completed = 0
        current = asyncio.current_task()
        try:
            for step in steps:
                # A sequence is one manual-control operation. No timer task
                # sends STOP between steps; the next DRIVE replaces the last.
                async with self._lock:
                    if self._sequence_task is not current:
                        return {
                            "success": False,
                            "completed_steps": completed,
                            "status": "Movement sequence superseded.",
                        }
                    if self._owner is not None and self._priority > MOTION_PRIORITY["manual"]:
                        return {
                            "success": False,
                            "completed_steps": completed,
                            "status": "Movement sequence rejected by higher-priority control.",
                        }
                    await self.drive.move(step["linear"], step["angular"])
                    self._generation += 1
                    self._owner = "manual"
                    self._priority = MOTION_PRIORITY["manual"]
                    self._linear = step["linear"]
                    self._angular = step["angular"]
                    self._last_error = None

                print(
                    f"[MOTION] sequence step {completed + 1}/{len(steps)} "
                    f"linear={step['linear']:.2f} angular={step['angular']:.2f} "
                    f"duration={step['duration']:.2f}"
                )
                await asyncio.sleep(step["duration"])
                completed += 1

            async with self._lock:
                if self._sequence_task is current:
                    await self.drive.stop()
                    self._generation += 1
                    self._clear_state()

            return {
                "success": True,
                "completed_steps": completed,
                "status": "Movement sequence completed and motors stopped.",
            }
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._last_error = str(error)
            async with self._lock:
                if self._sequence_task is current:
                    try:
                        await self.drive.stop()
                    finally:
                        self._generation += 1
                        self._clear_state()
            raise
        finally:
            async with self._lock:
                if self._sequence_task is current:
                    self._sequence_task = None

    async def stop(self, owner=None):
        async with self._lock:
            if owner is not None and self._owner != owner:
                return False

            await self._cancel_sequence_locked()
            await self._cancel_timer_locked()
            await self.drive.stop()
            self._generation += 1
            self._clear_state()
            print("[MOTION] STOP")
            return True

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
        await self.stop()
        await self.drive.disconnect()
