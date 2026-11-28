
import asyncio
import threading

MAX_DURATION = 10.0


class MovementTools:
    def __init__(self, registry, drive):
        self.drive = drive

        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True
        )
        self.thread.start()

        self._motion_task = None

        self._run(self.drive.connect())
        self._register_tools(registry)

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _run(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop
        )
        return future.result()

    def _register_tools(self, registry):
        registry.register(
            name="move_robot",
            description=(
                "Set robot movement. "
                "Linear: -1 to 1, positive forward. "
                "Angular: -1 to 1, positive left. "
                "Optional duration specifies how many seconds to move. "
                "Without duration, movement continues until another "
                "movement command or stop_robot."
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
            description="Immediately stop the robot.",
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

    async def _replace_motion(self, linear, angular, duration):
        old_task = self._motion_task

        if old_task is not None and not old_task.done():
            old_task.cancel()
            await asyncio.gather(
                old_task,
                return_exceptions=True
            )

        if duration is not None and duration <= 0:
            self._motion_task = None
            await self.drive.stop()
            return

        self._motion_task = asyncio.create_task(
            self._motion_loop(linear, angular, duration)
        )

    async def _motion_loop(self, linear, angular, duration):
        current_task = asyncio.current_task()

        print(
            f"[MOTOR] START linear={linear} "
            f"angular={angular} duration={duration}"
        )

        try:
            # Send exactly ONE movement command.
            # The Arduino maintains the motor output.
            await self.drive.move(linear, angular)

            print("[MOTOR] DRIVE COMMAND SENT")

            if duration is None:
                # Continuous movement: wait until cancelled
                # by another movement command or explicit STOP.
                await asyncio.Future()
            else:
                await asyncio.sleep(duration)

                if self._motion_task is current_task:
                    print("[MOTOR] TIMED MOVEMENT COMPLETE")
                    await self.drive.stop()
                    self._motion_task = None

        except asyncio.CancelledError:
            raise

        except Exception as error:
            print(f"[MOTOR] Movement error: {error}")

            if self._motion_task is current_task:
                self._motion_task = None
                await self.drive.stop()

    def move(self, linear, angular, duration=None):
        linear = max(-1.0, min(1.0, float(linear)))
        angular = max(-1.0, min(1.0, float(angular)))

        if duration is not None:
            duration = max(
                0.0,
                min(MAX_DURATION, float(duration))
            )

        self._run(
            self._replace_motion(linear, angular, duration)
        )

        return {
            "success": True,
            "linear": linear,
            "angular": angular,
            "duration": duration,
            "status": (
                "Timed movement started."
                if duration is not None
                else "Continuous movement started."
            )
        }

    async def _stop_motion(self):
        old_task = self._motion_task

        if old_task is not None and not old_task.done():
            old_task.cancel()
            await asyncio.gather(
                old_task,
                return_exceptions=True
            )

        self._motion_task = None
        await self.drive.stop()

    def stop(self):
        print("[MOTOR] EXPLICIT STOP")
        self._run(self._stop_motion())

        return {
            "success": True,
            "status": "Motors stopped."
        }

    def get_status(self):
        connected = (
            self.drive.client is not None
            and self.drive.client.is_connected
        )

        return {
            "connected": connected,
            "status": "connected" if connected else "disconnected"
        }

    def shutdown(self):
        if self.loop.is_running():
            try:
                self._run(self._stop_motion())
                self._run(self.drive.disconnect())
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=3)
