import asyncio
import math

from robot.core.contracts import MotionCommand
from robot.hardware.drive import DriveInterface


MAX_DURATION = 10.0


class MotionController:
    """Single async owner of the robot's differential-drive command stream."""

    def __init__(self, drive: DriveInterface, safety_guard=None):
        self.drive = drive
        self.safety_guard = safety_guard
        self._lock = asyncio.Lock()
        self._generation = 0
        self._timed_task = None
        self._closed = False

    @staticmethod
    def _normalize(linear, angular):
        linear = float(linear)
        angular = float(angular)
        if not math.isfinite(linear) or not math.isfinite(angular):
            raise ValueError("Movement values must be finite numbers.")
        return (
            max(-1.0, min(1.0, linear)),
            max(-1.0, min(1.0, angular))
        )

    async def connect(self):
        if self._closed:
            raise RuntimeError("Motion controller is shut down.")
        await self.drive.connect()

    async def move(self, linear: float, angular: float, duration=None):
        if self._closed:
            raise RuntimeError("Motion controller is shut down.")

        linear, angular = self._normalize(linear, angular)

        if duration is not None:
            duration = float(duration)
            if not math.isfinite(duration):
                raise ValueError("Movement duration must be a finite number.")
            duration = max(0.0, min(MAX_DURATION, duration))

        command = MotionCommand(linear=linear, angular=angular)
        if self.safety_guard is not None:
            command = self.safety_guard.validate(command)
            linear, angular = self._normalize(command.linear, command.angular)

        async with self._lock:
            self._generation += 1
            generation = self._generation

            previous = self._timed_task
            self._timed_task = None
            if previous is not None and not previous.done():
                previous.cancel()

            if duration == 0.0:
                await self.drive.stop()
                return {"linear": 0.0, "angular": 0.0, "duration": 0.0}

            # A replacement command is sent directly; no stale timer can stop it.
            await self.drive.move(linear, angular)

            if duration is not None:
                self._timed_task = asyncio.create_task(
                    self._stop_at_deadline(generation, duration)
                )

        return {
            "linear": linear,
            "angular": angular,
            "duration": duration
        }

    async def _stop_at_deadline(self, generation, duration):
        try:
            await asyncio.sleep(duration)
            async with self._lock:
                if generation != self._generation:
                    return
                await self.drive.stop()
                self._timed_task = None
        except asyncio.CancelledError:
            return

    async def stop(self):
        async with self._lock:
            self._generation += 1
            previous = self._timed_task
            self._timed_task = None
            if previous is not None and not previous.done():
                previous.cancel()
            await self.drive.stop()

    async def forward(self, speed=0.25, duration=1.0):
        await self.move(speed, 0.0, duration)

    async def reverse(self, speed=0.25, duration=1.0):
        await self.move(-speed, 0.0, duration)

    async def turn_left(self, speed=0.25, duration=1.0):
        await self.move(0.0, speed, duration)

    async def turn_right(self, speed=0.25, duration=1.0):
        await self.move(0.0, -speed, duration)

    async def shutdown(self):
        if self._closed:
            return
        try:
            await self.stop()
        finally:
            self._closed = True
            await self.drive.disconnect()
