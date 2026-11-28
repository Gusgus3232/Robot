import asyncio
import unittest

from robot.core.motion import MotionController
from robot.hardware.drive import BleMakeblockDrive


class FakeDrive:
    def __init__(self):
        self.is_connected = False
        self.commands = []

    async def connect(self):
        self.is_connected = True

    async def move(self, linear, angular):
        if not self.is_connected:
            raise RuntimeError("not connected")
        self.commands.append(("DRIVE", linear, angular))

    async def stop(self):
        if self.is_connected:
            self.commands.append(("STOP",))

    async def disconnect(self):
        self.is_connected = False


class MotionControllerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.drive = FakeDrive()
        self.controller = MotionController(self.drive)
        await self.controller.connect()
        self.drive.commands.clear()

    async def asyncTearDown(self):
        await self.controller.shutdown()

    async def test_continuous_move_sends_one_drive_command(self):
        await self.controller.move(0.5, 0.0)
        await asyncio.sleep(0.03)
        self.assertEqual(len(self.drive.commands), 1)
        self.assertEqual(self.drive.commands[0][0], "DRIVE")

        await self.controller.stop()
        self.assertEqual(self.drive.commands[-1], ("STOP",))

    async def test_timed_move_stops_after_duration(self):
        await self.controller.move(0.4, 0.0, duration=0.02)
        await asyncio.sleep(0.06)
        self.assertEqual(
            [command[0] for command in self.drive.commands],
            ["DRIVE", "STOP"]
        )
        status = await self.controller.get_status()
        self.assertIsNone(status["movement_owner"])

    async def test_sequence_transitions_without_intermediate_stop(self):
        result = await self.controller.run_sequence([
            {"linear": 0.0, "angular": 0.5, "duration": 0.02},
            {"linear": 0.4, "angular": 0.0, "duration": 0.02},
        ])
        self.assertTrue(result["success"])
        self.assertEqual(result["completed_steps"], 2)
        self.assertEqual(
            [command[0] for command in self.drive.commands],
            ["DRIVE", "DRIVE", "STOP"]
        )

    async def test_manual_owns_motors_over_navigation(self):
        await self.controller.move(0.2, 0.0, owner="navigation")
        await self.controller.move(0.6, 0.0, owner="manual")

        rejected = await self.controller.move(
            0.3, 0.0, owner="navigation"
        )
        self.assertFalse(rejected["accepted"])

        nav_stop = await self.controller.stop(owner="navigation")
        self.assertFalse(nav_stop["stopped"])

        status = await self.controller.get_status()
        self.assertEqual(status["movement_owner"], "manual")
        await self.controller.stop()
        self.assertEqual(self.drive.commands[-1], ("STOP",))

    async def test_navigation_deduplicates_without_blocking_manual_takeover(self):
        await self.controller.move(0.2, 0.0, owner="navigation")
        await self.controller.move(0.2, 0.0, owner="navigation")
        self.assertEqual(len(self.drive.commands), 1)

        await self.controller.move(0.2, 0.0, owner="manual")
        self.assertEqual(len(self.drive.commands), 2)

        rejected = await self.controller.move(0.2, 0.0, owner="navigation")
        self.assertFalse(rejected["accepted"])
        status = await self.controller.get_status()
        self.assertEqual(status["movement_owner"], "manual")

    async def test_new_manual_command_interrupts_sequence(self):
        sequence = asyncio.create_task(self.controller.run_sequence([
            {"linear": 0.2, "angular": 0.0, "duration": 1.0},
            {"linear": 0.0, "angular": 0.4, "duration": 1.0},
        ]))
        await asyncio.sleep(0.02)
        await self.controller.move(0.5, 0.0, owner="manual")
        result = await sequence

        self.assertFalse(result["success"])
        self.assertEqual(result["completed_steps"], 0)
        self.assertEqual(
            [command[0] for command in self.drive.commands],
            ["DRIVE", "DRIVE"]
        )
        status = await self.controller.get_status()
        self.assertEqual(status["movement_owner"], "manual")

 
class DifferentialDriveMixingTests(unittest.TestCase):
    def test_forward_and_reverse_drive_both_wheels(self):
        self.assertEqual(BleMakeblockDrive.mix(1.0, 0.0), (200, 200))
        self.assertEqual(BleMakeblockDrive.mix(-1.0, 0.0), (-200, -200))

    def test_turn_in_place_uses_opposite_wheel_commands(self):
        self.assertEqual(BleMakeblockDrive.mix(0.0, 1.0), (-200, 200))
        self.assertEqual(BleMakeblockDrive.mix(0.0, -1.0), (200, -200))

    def test_curved_drive_preserves_ratio(self):
        self.assertEqual(BleMakeblockDrive.mix(1.0, 0.5), (67, 200))


if __name__ == "__main__":
    unittest.main()
