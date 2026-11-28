import asyncio
import math

MAX_TIMED_DURATION = 60.0

MOTION_PRIORITY = {
    "navigation": 10,
    "manual": 20,
}


def _bounded_number(value, name, low, high):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return max(low, min(high, number))


class MotionController:
    """The single asynchronous authority that owns the physical drive."""

    def __init__(self, drive):
        self.drive = drive
        self._lock = asyncio.Lock()
        self._expiry_task = None
        self._sequence_task = None
        self._generation = 0
        self._owner = None
        self._priority = 0
        self._linear = 0.0
        self._angular = 0.0
        self._last_error = None

    async def connect(self):
        await self.drive.connect()
        try:
            # Establish a known safe motor state after every BLE connection.
            await self.drive.stop()
        except Exception:
            await self.drive.disconnect()
            raise
        self._owner = None
        self._priority = 0
        self._linear = 0.0
        self._angular = 0.0
        self._last_error = None

    async def _cancel_expiry_locked(self):
        task = self._expiry_task
        self._expiry_task = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def move(self, linear, angular, duration=None, owner="manual"):
        linear = _bounded_number(linear, "linear", -1.0, 1.0)
        angular = _bounded_number(angular, "angular", -1.0, 1.0)
        if owner not in MOTION_PRIORITY:
            raise ValueError(f"Unknown movement owner: {owner}")
        if duration is not None:
            duration = _bounded_number(
                duration, "duration", 0.0, MAX_TIMED_DURATION
            )

        current = asyncio.current_task()
        async with self._lock:
            priority = MOTION_PRIORITY[owner]
            if self._owner is not None and priority < self._priority:
                return {
                    "accepted": False,
                    "owner": self._owner,
                    "status": f"{self._owner} currently owns the motors."
                }

            # A new external command replaces any running sequence. A
            # sequence's own step commands must not cancel that sequence.
            sequence = self._sequence_task
            if sequence is not None and sequence is not current:
                sequence.cancel()
                await asyncio.gather(sequence, return_exceptions=True)
                if self._sequence_task is sequence:
                    self._sequence_task = None

            # Navigation polls frequently. Keep identical continuous commands
            # from generating redundant BLE writes, but only after checking
            # ownership so a manual override is never mistaken for success.
            if (
                self._owner == owner
                and self._linear == linear
                and self._angular == angular
                and duration is None
                and self._expiry_task is None
            ):
                return {
                    "accepted": True,
                    "owner": owner,
                    "linear": linear,
                    "angular": angular,
                    "duration": None,
                    "status": "Movement command unchanged."
                }

            await self._cancel_expiry_locked()

            if duration == 0:
                await self.drive.stop()
                self._clear_motion()
                return {"accepted": True, "owner": None, "status": "Motors stopped."}

            try:
                # One BLE DRIVE write. The MegaPi firmware holds this output
                # until another DRIVE or STOP command arrives.
                await self.drive.move(linear, angular)
            except Exception as error:
                self._last_error = str(error)
                self._clear_motion()
                try:
                    await self.drive.stop()
                except Exception as stop_error:
                    print(f"[MOTOR] Stop after failed DRIVE also failed: {stop_error}")
                raise

            self._generation += 1
            generation = self._generation
            self._owner = owner
            self._priority = priority
            self._linear = linear
            self._angular = angular
            self._last_error = None

            if duration is not None:
                self._expiry_task = asyncio.create_task(
                    self._expire_after(generation, duration)
                )

            print(
                f"[MOTOR] DRIVE owner={owner} linear={linear:.2f} "
                f"angular={angular:.2f} duration={duration}"
            )
            return {
                "accepted": True,
                "owner": owner,
                "linear": linear,
                "angular": angular,
                "duration": duration,
                "status": "Movement command accepted."
            }

    async def _expire_after(self, generation, duration):
        try:
            await asyncio.sleep(duration)
            async with self._lock:
                if generation != self._generation:
                    return
                await self.drive.stop()
                self._clear_motion()
                self._last_error = None
                self._expiry_task = None
                print("[MOTOR] Timed movement completed; STOP sent.")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._last_error = str(error)
            print(f"[MOTOR] Timed movement stop failed: {error}")
            async with self._lock:
                if generation == self._generation:
                    # Keep ownership latched when STOP could not be delivered.
                    # This prevents navigation from assuming the motors are idle.
                    self._expiry_task = None

    def _clear_motion(self):
        self._generation += 1
        self._owner = None
        self._priority = 0
        self._linear = 0.0
        self._angular = 0.0

    async def run_sequence(self, steps):
        current = asyncio.current_task()
        async with self._lock:
            existing = self._sequence_task
            if existing is not None and existing is not current and not existing.done():
                existing.cancel()
                await asyncio.gather(existing, return_exceptions=True)
            task = asyncio.create_task(self._sequence_runner(steps))
            self._sequence_task = task

        try:
            return await task
        finally:
            if self._sequence_task is task:
                self._sequence_task = None

    async def _sequence_runner(self, steps):
        completed = 0
        try:
            for step in steps:
                result = await self.move(
                    step["linear"], step["angular"], owner="manual"
                )
                if not result["accepted"]:
                    return {
                        "success": False,
                        "completed_steps": completed,
                        "status": "Sequence interrupted by another motion owner."
                    }
                await asyncio.sleep(step["duration"])
                completed += 1

            await self.stop(owner="manual")
            return {
                "success": True,
                "completed_steps": completed,
                "status": "Movement sequence completed and motors stopped."
            }
        except asyncio.CancelledError:
            return {
                "success": False,
                "completed_steps": completed,
                "status": "Movement sequence cancelled by a newer command or stop."
            }

    async def stop(self, owner=None):
        current = asyncio.current_task()
        async with self._lock:
            if owner is not None and self._owner != owner:
                return {
                    "stopped": False,
                    "owner": self._owner,
                    "status": f"Stop ignored; {self._owner or 'no controller'} owns the motors."
                }

            sequence = self._sequence_task
            if sequence is not None and sequence is not current:
                sequence.cancel()
                await asyncio.gather(sequence, return_exceptions=True)
                if self._sequence_task is sequence:
                    self._sequence_task = None

            await self._cancel_expiry_locked()
            await self.drive.stop()
            self._clear_motion()
            self._last_error = None
            print("[MOTOR] STOP")
            return {"stopped": True, "owner": None, "status": "Motors stopped."}

    async def get_status(self):
        async with self._lock:
            connected = bool(getattr(self.drive, "is_connected", False))
            return {
                "connected": connected,
                "status": "connected" if connected else "disconnected",
                "movement_owner": self._owner,
                "linear": self._linear,
                "angular": self._angular,
                "last_error": self._last_error
            }

    async def shutdown(self):
        try:
            await self.stop()
        finally:
            await self.drive.disconnect()
