import asyncio
from abc import ABC, abstractmethod
from collections import deque

from bleak import BleakClient, BleakScanner


SERVICE_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "0000ffe3-0000-1000-8000-00805f9b34fb"
NOTIFY_UUID = "0000ffe2-0000-1000-8000-00805f9b34fb"
ACK_TIMEOUT_SECONDS = 3.0


class DriveInterface(ABC):
    @property
    def is_connected(self):
        """Return transport state without I/O, or None when it is unknown."""
        return None

    @abstractmethod
    async def connect(self):
        raise NotImplementedError

    @abstractmethod
    async def move(self, linear: float, angular: float):
        raise NotImplementedError

    @abstractmethod
    async def stop(self):
        raise NotImplementedError

    @abstractmethod
    async def disconnect(self):
        raise NotImplementedError

    @abstractmethod
    async def get_status(self):
        raise NotImplementedError


class BleMakeblockDrive(DriveInterface):
    """BLE transport that waits for firmware replies, not just GATT writes."""

    def __init__(self, device_name="makeblock", max_output=200):
        self.device_name = device_name.lower()
        self.max_output = max_output
        self.client = None
        self.write_characteristic = None
        self.write_response = False
        self.command_lock = asyncio.Lock()
        self._pending = deque()
        self._rx_buffer = ""
        self._last_reply = None
        self._last_status = None

    @property
    def is_connected(self):
        return bool(self.client and self.client.is_connected)

    async def connect(self):
        print("[BLE] Searching for Makeblock robot...")
        devices = await BleakScanner.discover(timeout=10)
        device = next(
            (d for d in devices if d.name and self.device_name in d.name.lower()),
            None
        )
        if device is None:
            raise RuntimeError("Makeblock BLE device not found.")

        print(f"[BLE] Found: {device.name}")
        self.client = BleakClient(device)
        await self.client.connect()
        if not self.client.is_connected:
            raise RuntimeError("BLE connection failed.")

        service = self.client.services.get_service(SERVICE_UUID)
        if service is None:
            raise RuntimeError("Makeblock BLE service FFE1 not found.")

        self.write_characteristic = service.get_characteristic(WRITE_UUID)
        notify_characteristic = service.get_characteristic(NOTIFY_UUID)
        if self.write_characteristic is None or notify_characteristic is None:
            raise RuntimeError("Required BLE characteristics FFE2/FFE3 not found.")

        properties = self.write_characteristic.properties
        if "write-without-response" in properties:
            self.write_response = False
        elif "write" in properties:
            self.write_response = True
        else:
            raise RuntimeError("FFE3 does not support writing.")

        await self.client.start_notify(notify_characteristic, self._notification_handler)
        pong = await self._send("PING")
        if pong != "OK PONG":
            raise RuntimeError(f"Unexpected motor-controller handshake: {pong}")
        print("[BLE] Connected; firmware protocol handshake passed.")

    def _notification_handler(self, sender, data):
        # Firmware replies are ASCII. Ignore invalid/non-ASCII bytes so a
        # fragmented or noisy notification cannot turn the startup banner
        # into "\\ufffdREADY" and accidentally satisfy a pending command.
        self._rx_buffer += data.decode("ascii", errors="ignore")
        while "\n" in self._rx_buffer:
            line, self._rx_buffer = self._rx_buffer.split("\n", 1)
            line = "".join(
                character for character in line
                if 32 <= ord(character) <= 126
            ).strip()
            if not line:
                continue
            if line.upper() == "READY":
                print("[BLE RX] Ignored firmware startup banner.", flush=True)
                continue
            self._last_reply = line
            if line.startswith("OK STATUS "):
                self._last_status = self._parse_status(line)
            print(f"\n[BLE RX] {line}", flush=True)
            if self._pending:
                future = self._pending.popleft()
                if not future.done():
                    future.set_result(line)

    @staticmethod
    def _parse_status(reply):
        # Firmware reports commanded output, not measured wheel rotation.
        parts = reply.split()
        if (
            len(parts) != 7
            or parts[0:3] != ["OK", "STATUS", "OUTPUT"]
            or parts[5] != "WATCHDOG"
        ):
            raise RuntimeError(f"Malformed firmware status: {reply}")
        try:
            return {
                "left_output": int(parts[3]),
                "right_output": int(parts[4]),
                "watchdog_state": parts[6],
                "feedback_type": "commanded_motor_output"
            }
        except (ValueError, IndexError) as error:
            raise RuntimeError(f"Malformed firmware status: {reply}") from error

    async def _send(self, command):
        if not self.client or not self.client.is_connected:
            raise RuntimeError("BLE is not connected.")
        if self.write_characteristic is None:
            raise RuntimeError("BLE write characteristic unavailable.")

        async with self.command_lock:
            loop = asyncio.get_running_loop()
            reply_future = loop.create_future()
            self._pending.append(reply_future)
            payload = (command.strip() + "\n").encode("utf-8")
            try:
                for offset in range(0, len(payload), 20):
                    await self.client.write_gatt_char(
                        self.write_characteristic,
                        payload[offset:offset + 20],
                        response=self.write_response
                    )
                    if offset + 20 < len(payload):
                        await asyncio.sleep(0.02)

                reply = await asyncio.wait_for(
                    reply_future, timeout=ACK_TIMEOUT_SECONDS
                )
            except Exception:
                if not reply_future.done():
                    reply_future.cancel()
                try:
                    self._pending.remove(reply_future)
                except ValueError:
                    pass
                raise

            if reply.startswith("ERR "):
                raise RuntimeError(f"Firmware rejected {command!r}: {reply}")
            if not reply.startswith("OK "):
                raise RuntimeError(f"Unexpected firmware reply to {command!r}: {reply}")
            return reply

    async def move(self, linear, angular):
        linear = max(-1.0, min(1.0, float(linear)))
        angular = max(-1.0, min(1.0, float(angular)))
        left = linear - angular
        right = linear + angular
        scale = max(1.0, abs(left), abs(right))
        left_motor = round((left / scale) * self.max_output)
        right_motor = round((right / scale) * self.max_output)
        print(
            f"[DRIVE] Request linear={linear:.2f} angular={angular:.2f}; "
            f"motor outputs left={left_motor} right={right_motor}"
        )
        reply = await self._send(f"DRIVE {left_motor} {right_motor}")
        if not reply.startswith("OK DRIVE ACCEPTED "):
            raise RuntimeError(f"Unexpected DRIVE acknowledgement: {reply}")
        return {
            "accepted": True,
            "reply": reply,
            "left_output": left_motor,
            "right_output": right_motor,
            "feedback_type": "command_acknowledgement_only"
        }

    async def stop(self):
        if self.client and self.client.is_connected:
            reply = await self._send("STOP")
            if reply != "OK STOP":
                raise RuntimeError(f"Unexpected STOP acknowledgement: {reply}")
            return {"accepted": True, "reply": reply}
        raise RuntimeError("Cannot stop: BLE is disconnected.")

    async def get_status(self):
        if not self.client or not self.client.is_connected:
            return {"connected": False, "feedback_type": "unavailable"}
        reply = await self._send("STATUS")
        status = self._parse_status(reply)
        return {
            "connected": True,
            **status,
            "feedback_type": "commanded_motor_output_not_encoder_feedback"
        }

    async def disconnect(self):
        if self.client and self.client.is_connected:
            try:
                await self.stop()
            finally:
                await self.client.disconnect()
        print("[BLE] Disconnected.")


class SimulatedDrive(DriveInterface):
    def __init__(self):
        self.linear = 0.0
        self.angular = 0.0
        self._connected = False

    @property
    def is_connected(self):
        return self._connected

    async def connect(self):
        self._connected = True
        print("[SIM] Drive connected")

    async def move(self, linear, angular):
        self.linear, self.angular = linear, angular
        print(f"[SIM] Linear: {linear:.3f} Angular: {angular:.3f}")
        return {"accepted": True, "feedback_type": "simulation"}

    async def stop(self):
        self.linear = self.angular = 0.0
        print("[SIM] STOP")
        return {"accepted": True}

    async def get_status(self):
        return {
            "connected": self._connected,
            "linear": self.linear,
            "angular": self.angular,
            "feedback_type": "simulation"
        }

    async def disconnect(self):
        await self.stop()
        self._connected = False
        print("[SIM] Drive disconnected")
