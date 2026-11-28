
import asyncio

from robot.core.contracts import MotionCommand
from robot.safety.guard import SafetyGuard
from robot.hardware.drive import BleMakeblockDrive


async def main():
    print("Autonomous Robot — Build 002")

    drive = BleMakeblockDrive()
    guard = SafetyGuard()

    try:
        await drive.connect()

        print("BLE active. Robot ready.")

        while True:
            command = MotionCommand(
                linear=0.0,
                angular=0.0
            )

            safe_command = guard.validate(command)

            await drive.move(
                safe_command.linear,
                safe_command.angular
            )

            await asyncio.sleep(0.1)

    except KeyboardInterrupt:
        print("\nShutdown requested.")

    finally:
        await drive.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
