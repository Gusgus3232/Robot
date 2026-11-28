
import asyncio

from robot.hardware.drive import BleMakeblockDrive


async def main():
    drive = BleMakeblockDrive()

    try:
        await drive.connect()

        print("\nForward at full output for 5 seconds...")
        await drive.move(1.0, 0.0)
        await asyncio.sleep(5)

        print("Stopping...")
        await drive.stop()

        await asyncio.sleep(2)

        print("\nReverse at full output for 5 seconds...")
        await drive.move(-1.0, 0.0)
        await asyncio.sleep(5)

        print("Stopping...")
        await drive.stop()

    finally:
        await drive.disconnect()


asyncio.run(main())
