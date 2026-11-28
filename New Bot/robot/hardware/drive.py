
import asyncio
from abc import ABC, abstractmethod

from bleak import BleakClient, BleakScanner


SERVICE_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "0000ffe3-0000-1000-8000-00805f9b34fb"
NOTIFY_UUID = "0000ffe2-0000-1000-8000-00805f9b34fb"


class DriveInterface(ABC):
    @abstractmethod
    async def connect(self):
        pass

    @abstractmethod
    async def move(self, linear: float, angular: float):
        pass

    @abstractmethod
    async def stop(self):
        pass

    @abstractmethod
    async def disconnect(self):
        pass


class BleMakeblockDrive(DriveInterface):
    def __init__(self, device_name="makeblock", max_output=200):
        self.device_name = device_name.lower()
        self.max_output = max_output

        self.client = None
        self.write_characteristic = None
        self.write_response = False
        self.command_lock = asyncio.Lock()

    async def connect(self):
        print("[BLE] Searching for Makeblock robot...")

        devices = await BleakScanner.discover(timeout=10)

        device = next(
            (
                d for d in devices
                if d.name and self.device_name in d.name.lower()
            ),
            None
        )

        if device is None:
            raise RuntimeError("Makeblock BLE device not found.")

        print(f"[BLE] Found: {device.name}")

        self.client = BleakClient(device)
        await self.client.connect()

        if not self.client.is_connected:
            raise RuntimeError("BLE connection failed.")

        services = self.client.services
        service = services.get_service(SERVICE_UUID)

        if service is None:
            raise RuntimeError("Makeblock BLE service FFE1 not found.")

        self.write_characteristic = service.get_characteristic(WRITE_UUID)
        notify_characteristic = service.get_characteristic(NOTIFY_UUID)

        if self.write_characteristic is None:
            raise RuntimeError("Write characteristic FFE3 not found.")

        if notify_characteristic is None:
            raise RuntimeError("Notify characteristic FFE2 not found.")

        properties = self.write_characteristic.properties

        if "write-without-response" in properties:
            self.write_response = False
        elif "write" in properties:
            self.write_response = True
        else:
            raise RuntimeError("FFE3 does not support writing.")

        await self.client.start_notify(
            notify_characteristic,
            self._notification_handler
        )

        print("[BLE] Connected successfully.")

    def _notification_handler(self, sender, data):
        message = data.decode(
            "utf-8",
            errors="replace"
        ).strip()

        if message and message != "READY":
            print(f"\n[BLE RX] {message}", flush=True)

    async def _send(self, command):
        if not self.client or not self.client.is_connected:
            raise RuntimeError("BLE is not connected.")

        if self.write_characteristic is None:
            raise RuntimeError("BLE write characteristic unavailable.")

        payload = (command.strip() + "\n").encode("utf-8")

        async with self.command_lock:
            for offset in range(0, len(payload), 20):
                chunk = payload[offset:offset + 20]

                await self.client.write_gatt_char(
                    self.write_characteristic,
                    chunk,
                    response=self.write_response
                )

                if offset + 20 < len(payload):
                    await asyncio.sleep(0.02)

    async def move(self, linear, angular):
        linear = max(-1.0, min(1.0, float(linear)))
        angular = max(-1.0, min(1.0, float(angular)))

        left = linear - angular
        right = linear + angular

        scale = max(1.0, abs(left), abs(right))

        left /= scale
        right /= scale

        left_motor = round(left * self.max_output)
        right_motor = round(right * self.max_output)

        print(
            f"[DRIVE DEBUG] "
            f"linear={linear:.2f} "
            f"angular={angular:.2f} "
            f"left={left_motor} "
            f"right={right_motor}"
        )

        await self._send(f"DRIVE {left_motor} {right_motor}")

    async def stop(self):
        if self.client and self.client.is_connected:
            print("[DRIVE DEBUG] STOP")
            await self._send("STOP")

    async def disconnect(self):
        if self.client and self.client.is_connected:
            try:
                await self.stop()
            finally:
                await self.client.disconnect()

        print("[BLE] Disconnected.")


class SimulatedDrive(DriveInterface):
    async def connect(self):
        print("[SIM] Drive connected")

    async def move(self, linear, angular):
        print(
            f"[SIM] Linear: {linear:.3f} "
            f"Angular: {angular:.3f}"
        )

    async def stop(self):
        print("[SIM] STOP")

    async def disconnect(self):
        await self.stop()
        print("[SIM] Drive disconnected")
