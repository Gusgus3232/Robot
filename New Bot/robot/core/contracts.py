
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class MotionCommand:
    linear: float = 0.0
    angular: float = 0.0
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.monotonic()


@dataclass
class RobotState:
    connected: bool = False
    emergency_stop: bool = False
    battery_voltage: Optional[float] = None
    last_command_time: float = 0.0


@dataclass
class Observation:
    image: object = None
    audio: object = None
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.monotonic()
