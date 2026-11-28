import asyncio
from abc import ABC, abstractmethod

from bleak import BleakClient, BleakScanner


SERVICE_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "0000ffe3-0000-1000-8000-00805f9b34fb"
NOTIFY_UUID = "0000ffe2-0000-1000-8000-00805f9b34fb"
BLE_PACKET_SIZE = 20


class DriveInterface(ABC):
    @property
    @abstractmethod
    def is_connected(self):
        pass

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
    """BLE transport and differential-drive mixer for the MegaPi firmware."""

    def __init__(self, device_name="makeblock", max_output=200):
        self.device_name = device_name.lower()
        self.max_output = max(1, min(255, int(max_output)))
        self.client = None
        self.write_characteristic = None
        self.notify_characteristic = None
        self.write_response = False
        self.command_lock = asyncio.Lock()
        self._notification_buffer = ""
        self._pending_ack = None

    @property
    def is_connected(self):
        return self.client is not None and self.client.is_connected

    async def connect(self):
        if self.is_connected:
            return

        print("[BLE] Searching for Makeblock motor controller...")
        devices = await BleakScanner.discover(timeout=10)
        device = next(
            (
                item for item in devices
                if item.name and self.device_name in item.name.lower()
            ),
            None
        )
        if device is None:
            raise RuntimeError(
                f"BLE device containing '{self.device_name}' was not found."
            )

        print(f"[BLE] Found: {device.name}")
        client = BleakClient(device)
        try:
            await client.connect()
            if not client.is_connected:
                raise RuntimeError("BLE connection failed.")

            service = client.services.get_service(SERVICE_UUID)
            if service is None:
                raise RuntimeError("Makeblock BLE service FFE1 not found.")

            write_characteristic = service.get_characteristic(WRITE_UUID)
            notify_characteristic = service.get_characteristic(NOTIFY_UUID)
            if write_characteristic is None:
                raise RuntimeError("BLE write characteristic FFE3 not found.")
            if notify_characteristic is None:
                raise RuntimeError("BLE notify characteristic FFE2 not found.")

            properties = write_characteristic.properties
            if "write-without-response" in properties:
                write_response = False
            elif "write" in properties:
                write_response = True
            else:
                raise RuntimeError("FFE3 does not support writing.")

            self.client = client
            self.write_characteristic = write_characteristic
            self.notify_characteristic = notify_characteristic
            self.write_response = write_response
            self._notification_buffer = ""

            await client.start_notify(
                notify_characteristic,
                self._notification_handler
            )
        except Exception:
            if client.is_connected:
                await client.disconnect()
            self.client = None
            self.write_characteristic = None
            self.notify_characteristic = None
            raise

        print("[BLE] Motor controller connected.")

    def _notification_handler(self, sender, data):
        fragment = data.decode("utf-8", errors="replace")
        self._notification_buffer += fragment
        while "\n" in self._notification_buffer:
            line, self._notification_buffer = self._notification_buffer.split("\n", 1)
            line = line.strip()
            if line and line != "READY":
                pending = self._pending_ack
                if pending is not None:
                    expected, future = pending
                    if line.startswith(expected) and not future.done():
                        future.set_result(line)
                print(f"[BLE RX] {line}", flush=True)

    async def _send(self, command):
        if not self.is_connected:
            raise RuntimeError("BLE motor controller is disconnected.")
        if self.write_characteristic is None:
            raise RuntimeError("BLE write characteristic is unavailable.")

        normalized_command = command.strip()
        payload = (normalized_command + "\n").encode("utf-8")
        expected_ack = None
        if normalized_command.startswith("DRIVE "):
            expected_ack = "OK DRIVE"
        elif normalized_command == "STOP":
            expected_ack = "OK STOP"
        elif normalized_command == "STATUS":
            expected_ack = "OK STATUS"

        async with self.command_lock:
            loop = asyncio.get_running_loop()
            pending = None
            if expected_ack is not None:
                pending = (expected_ack, loop.create_future())
                self._pending_ack = pending

            try:
                for offset in range(0, len(payload), BLE_PACKET_SIZE):
                    packet = payload[offset:offset + BLE_PACKET_SIZE]
                    await self.client.write_gatt_char(
                        self.write_characteristic,
                        packet,
                        response=self.write_response
                    )
                    if offset + BLE_PACKET_SIZE < len(payload):
                        await asyncio.sleep(0.02)

                if pending is not None:
                    try:
                        return await asyncio.wait_for(pending[1], timeout=2.0)
                    except asyncio.TimeoutError as error:
                        raise RuntimeError(
                            f"Motor firmware did not acknowledge {normalized_command!r}."
                        ) from error
            finally:
                if self._pending_ack is pending:
                    self._pending_ack = None

    @staticmethod
    def mix(linear, angular, max_output=200):
        linear = max(-1.0, min(1.0, float(linear)))
        angular = max(-1.0, min(1.0, float(angular)))

        # Differential drive: positive angular turns left in place when
        # linear is zero. Normalize the pair to preserve the requested ratio.
        left = linear - angular
        right = linear + angular
        scale = max(1.0, abs(left), abs(right))
        left_output = round((left / scale) * max_output)
        right_output = round((right / scale) * max_output)
        return left_output, right_output

    async def move(self, linear, angular):
        left, right = self.mix(linear, angular, self.max_output)
        print(
            f"[DRIVE] linear={float(linear):.2f} angular={float(angular):.2f} "
            f"left={left} right={right}"
        )
        # One command per change. The Arduino retains motor output itself.
        await self._send(f"DRIVE {left} {right}")

    async def stop(self):
        if not self.is_connected:
            raise RuntimeError("Cannot send STOP: BLE motor controller is disconnected.")
        await self._send("STOP")

    async def disconnect(self):
        client = self.client
        if client is not None and client.is_connected:
            try:
                await self.stop()
            finally:
                await client.disconnect()

        self.client = None
        self.write_characteristic = None
        self.notify_characteristic = None
        self._notification_buffer = ""
        self._pending_ack = None
        print("[BLE] Disconnected.")


class SimulatedDrive(DriveInterface):
    def __init__(self):
        self._connected = False
        self.commands = []

    @property
    def is_connected(self):
        return self._connected

    async def connect(self):
        self._connected = True
        print("[SIM] Drive connected")

    async def move(self, linear, angular):
        if not self._connected:
            raise RuntimeError("Simulated drive is disconnected.")
        self.commands.append(("DRIVE", float(linear), float(angular)))
        print(f"[SIM] DRIVE linear={linear:.3f} angular={angular:.3f}")

    async def stop(self):
        if self._connected:
            self.commands.append(("STOP",))
            print("[SIM] STOP")

    async def disconnect(self):
        await self.stop()
        self._connected = False
        print("[SIM] Drive disconnected")
