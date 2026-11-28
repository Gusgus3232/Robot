
import asyncio

from robot.hardware.drive import BleMakeblockDrive
from robot.core.motion import MotionController


async def main():
    drive = BleMakeblockDrive()
    motion = MotionController(drive)

    await drive.connect()

    try:
        print("\nBLE connected. Movement tests ready.")

        tests = [
            ("FORWARD", motion.forward),
            ("REVERSE", motion.reverse),
            ("TURN LEFT", motion.turn_left),
            ("TURN RIGHT", motion.turn_right),
        ]

        for name, action in tests:
            input(f"\nPress Enter to test {name}, or Ctrl+C to quit...")

            print(f"Testing {name}")
            await action(speed=0.15, duration=0.6)
            print("Stopped.")

        print("\nAll movement tests completed.")

    finally:
        await drive.stop()
        await drive.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nTest interrupted.")
