import asyncio
import math
import uuid

from robot.core.contracts import MotionCommand
from robot.hardware.drive import DriveInterface


MAX_DURATION = 10.0
MAX_SEQUENCE_STEPS = 32


class MotionController:
    """Single async owner for direct, timed, and sequenced motor commands."""

    def __init__(self, drive: DriveInterface, safety_guard=None):
        self.drive = drive
        self.safety_guard = safety_guard
        self._lock = asyncio.Lock()
        self._generation = 0
        self._activity_task = None
        self._closed = False
        self._status = {
            "state": "disconnected",
            "mode": "idle",
            "linear": 0.0,
            "angular": 0.0,
            "sequence_id": None,
            "current_step": 0,
            "total_steps": 0,
            "last_error": None
        }

    @staticmethod
    def _normalize(linear, angular):
        linear, angular = float(linear), float(angular)
        if not math.isfinite(linear) or not math.isfinite(angular):
            raise ValueError("Movement values must be finite numbers.")
        return max(-1.0, min(1.0, linear)), max(-1.0, min(1.0, angular))

    @staticmethod
    def _duration(value):
        duration = float(value)
        if not math.isfinite(duration) or duration <= 0 or duration > MAX_DURATION:
            raise ValueError(f"Duration must be greater than 0 and at most {MAX_DURATION:g} seconds.")
        return duration

    async def connect(self):
        if self._closed:
            raise RuntimeError("Motion controller is shut down.")
        await self.drive.connect()
        self._status.update(state="idle", mode="idle", last_error=None)

    async def _cancel_activity_locked(self):
        task = self._activity_task
        self._activity_task = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def move(self, linear, angular, duration=None):
        if self._closed:
            raise RuntimeError("Motion controller is shut down.")
        linear, angular = self._normalize(linear, angular)
        if duration is not None:
            duration = self._duration(duration)

        command = MotionCommand(linear=linear, angular=angular)
        if self.safety_guard is not None:
            command = self.safety_guard.validate(command)
            linear, angular = self._normalize(command.linear, command.angular)

        async with self._lock:
            self._generation += 1
            generation = self._generation
            await self._cancel_activity_locked()
            await self.drive.move(linear, angular)
            self._status.update(
                state="running", mode="timed" if duration is not None else "continuous",
                linear=linear, angular=angular, sequence_id=None,
                current_step=0, total_steps=0, last_error=None
            )
            if duration is not None:
                self._activity_task = asyncio.create_task(
                    self._timed_stop(generation, duration)
                )

        return {
            "linear": linear, "angular": angular, "duration": duration,
            "state": "running", "command_acknowledged": True
        }

    async def _timed_stop(self, generation, duration):
        try:
            await asyncio.sleep(duration)
            async with self._lock:
                if generation != self._generation:
                    return
                await self.drive.stop()
                self._activity_task = None
                self._status.update(
                    state="idle", mode="idle", linear=0.0, angular=0.0
                )
        except asyncio.CancelledError:
            return
        except Exception as error:
            async with self._lock:
                if generation == self._generation:
                    self._status.update(state="error", last_error=str(error))
            raise

    async def execute_sequence(self, steps):
        if self._closed:
            raise RuntimeError("Motion controller is shut down.")
        if not isinstance(steps, list) or not steps or len(steps) > MAX_SEQUENCE_STEPS:
            raise ValueError(f"Sequence must contain 1 to {MAX_SEQUENCE_STEPS} steps.")

        validated = []
        for index, step in enumerate(steps, 1):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index} must be an object.")
            if "linear" not in step or "angular" not in step or "duration" not in step:
                raise ValueError(f"Step {index} requires linear, angular, and duration.")
            linear, angular = self._normalize(step["linear"], step["angular"])
            duration = self._duration(step["duration"])
            validated.append({"linear": linear, "angular": angular, "duration": duration})

        async with self._lock:
            self._generation += 1
            generation = self._generation
            await self._cancel_activity_locked()
            sequence_id = uuid.uuid4().hex[:10]
            self._status.update(
                state="queued", mode="sequence", linear=0.0, angular=0.0,
                sequence_id=sequence_id, current_step=0,
                total_steps=len(validated), last_error=None
            )
            self._activity_task = asyncio.create_task(
                self._run_sequence(generation, sequence_id, validated)
            )

        return {
            "success": True, "sequence_id": sequence_id,
            "state": "running", "total_steps": len(validated),
            "command_acknowledged": False
        }

    async def _run_sequence(self, generation, sequence_id, steps):
        try:
            for index, step in enumerate(steps, 1):
                async with self._lock:
                    if generation != self._generation:
                        return
                    await self.drive.move(step["linear"], step["angular"])
                    self._status.update(
                        state="running", mode="sequence",
                        linear=step["linear"], angular=step["angular"],
                        current_step=index
                    )
                await asyncio.sleep(step["duration"])

            async with self._lock:
                if generation != self._generation:
                    return
                await self.drive.stop()
                self._activity_task = None
                self._status.update(
                    state="completed", mode="idle", linear=0.0, angular=0.0,
                    current_step=len(steps)
                )
        except asyncio.CancelledError:
            return
        except Exception as error:
            async with self._lock:
                if generation == self._generation:
                    try:
                        await self.drive.stop()
                    finally:
                        self._activity_task = None
                        self._status.update(
                            state="error", mode="idle", linear=0.0,
                            angular=0.0, last_error=str(error)
                        )

    async def stop(self):
        async with self._lock:
            self._generation += 1
            await self._cancel_activity_locked()
            await self.drive.stop()
            self._status.update(
                state="stopped", mode="idle", linear=0.0, angular=0.0,
                sequence_id=None, current_step=0, total_steps=0
            )
        return {"state": "stopped", "command_acknowledged": True}

    async def get_status(self):
        async with self._lock:
            status = dict(self._status)
        hardware = await self.drive.get_status()
        status["hardware"] = hardware
        return status

    async def shutdown(self):
        if self._closed:
            return
        try:
            await self.stop()
        finally:
            self._closed = True
            await self.drive.disconnect()
