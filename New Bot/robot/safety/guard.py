
import time
from robot.core.contracts import MotionCommand


class SafetyGuard:
    def __init__(
        self,
        max_linear=1.0,
        max_angular=1.0,
        command_timeout=0.5
    ):
        self.max_linear = max_linear
        self.max_angular = max_angular
        self.command_timeout = command_timeout
        self.emergency_stop = False

    def stop(self):
        self.emergency_stop = True

    def release(self):
        self.emergency_stop = False

    def validate(self, command: MotionCommand):
        if self.emergency_stop:
            return MotionCommand()

        age = time.monotonic() - command.timestamp

        if age > self.command_timeout or age < 0:
            return MotionCommand()

        linear = max(
            -self.max_linear,
            min(self.max_linear, command.linear)
        )

        angular = max(
            -self.max_angular,
            min(self.max_angular, command.angular)
        )

        return MotionCommand(
            linear=linear,
            angular=angular
        )
