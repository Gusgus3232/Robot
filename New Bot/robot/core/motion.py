
import asyncio

from robot.core.contracts import MotionCommand
from robot.hardware.drive import DriveInterface


class MotionController:
    def __init__(self, drive: DriveInterface, safety_guard=None):
        self.drive = drive
        self.safety_guard = safety_guard
        self.update_interval = 0.1  # Refresh motor commands at 10 Hz

    async def move(self, linear: float, angular: float):
        command = MotionCommand(
            linear=float(linear),
            angular=float(angular)
        )

        if self.safety_guard is not None:
            command = self.safety_guard.validate(command)

        await self.drive.move(command.linear, command.angular)

    async def stop(self):
        # Normal stop; does not latch the emergency-stop state.
        await self.drive.stop()

    async def _timed_move(self, linear, angular, duration):
        if duration <= 0:
            await self.stop()
            return

        loop = asyncio.get_running_loop()
        deadline = loop.time() + duration

        try:
            while loop.time() < deadline:
                await self.move(linear, angular)
                remaining = deadline - loop.time()
                await asyncio.sleep(
                    min(self.update_interval, remaining)
                )
        finally:
            await self.stop()

    async def forward(self, speed=0.25, duration=1.0):
        await self._timed_move(speed, 0.0, duration)

    async def reverse(self, speed=0.25, duration=1.0):
        await self._timed_move(-speed, 0.0, duration)

    async def turn_left(self, speed=0.25, duration=1.0):
        await self._timed_move(0.0, speed, duration)

    async def turn_right(self, speed=0.25, duration=1.0):
        await self._timed_move(0.0, -speed, duration)
