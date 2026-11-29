import asyncio
import threading

from robot.core.capabilities import (
    CapabilityAvailability,
    CapabilityDescriptor,
    CapabilityFeedback,
    CapabilityInput,
    CapabilityOutput,
)
from robot.core.motion import MotionController


class MovementTools:
    """Synchronous tool boundary for the asynchronous motion controller."""

    def __init__(
        self, registry, drive, controller=None, capability_registry=None
    ):
        self.drive = drive
        self.controller = controller or MotionController(drive)
        self.capability_registry = capability_registry
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(
            target=self._run_loop, name="robot-motion-loop", daemon=True
        )
        self._closed = False
        self._lifecycle_lock = threading.Lock()
        self.thread.start()
        try:
            self._run(self.controller.connect())
            self._register_tools(registry)
            if self.capability_registry is not None:
                self._register_body_capabilities()
        except Exception:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=3)
            raise

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _run(self, coroutine):
        if self._closed or not self.loop.is_running():
            if hasattr(coroutine, "close"):
                coroutine.close()
            raise RuntimeError("Movement controller is not running.")
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        return future.result()

    def _register_body_capabilities(self):
        self.capability_registry.register(
            CapabilityDescriptor(
                identifier="locomotion.differential_drive",
                name="Differential-drive base motion",
                kind="actuator",
                interaction_mode="command",
                domain="locomotion",
                description=(
                    "Apply normalized forward/reverse and yaw commands to the "
                    "robot's differential-drive base."
                ),
                inputs=(
                    CapabilityInput(
                        name="linear",
                        value_type="number",
                        description=(
                            "Normalized forward/reverse command; positive is "
                            "forward and negative is reverse."
                        ),
                        unit="normalized_command",
                        minimum=-1.0,
                        maximum=1.0,
                    ),
                    CapabilityInput(
                        name="angular",
                        value_type="number",
                        description=(
                            "Normalized yaw command; positive turns left and "
                            "negative turns right."
                        ),
                        unit="normalized_command",
                        minimum=-1.0,
                        maximum=1.0,
                    ),
                    CapabilityInput(
                        name="duration",
                        value_type="number",
                        description=(
                            "Optional command duration. If omitted, the command "
                            "continues until replaced or stopped."
                        ),
                        required=False,
                        unit="seconds",
                        minimum=0.0,
                        exclusive_minimum=True,
                    ),
                ),
                outputs=(
                    CapabilityOutput("success", "boolean", "Whether the movement wrapper completed without raising an error."),
                    CapabilityOutput("linear", "number", "Accepted normalized linear command.", unit="normalized_command"),
                    CapabilityOutput("angular", "number", "Accepted normalized angular command.", unit="normalized_command"),
                    CapabilityOutput("duration", "number", "Requested timed duration; null for continuous motion.", unit="seconds", nullable=True),
                    CapabilityOutput("state", "string", "MotionController state after command dispatch."),
                    CapabilityOutput("command_acknowledged", "boolean", "Whether the firmware acknowledged the command."),
                    CapabilityOutput("status", "string", "Human-readable acknowledgement and feedback limitation."),
                ),
                preconditions=(
                    "The shared MotionController is initialized and its drive interface is connected.",
                ),
                constraints=(
                    "Linear and angular inputs are normalized to the inclusive range [-1, 1].",
                    "The controller serializes commands through the single shared drive interface.",
                    "The active MotionController has no SafetyGuard attached; this is not a safety-rated emergency-stop interlock.",
                    "Omitting duration requests continuous motion until another command or stop replaces it.",
                    "A timed command is stopped by the MotionController after the requested duration.",
                ),
                possible_effects=(
                    "May translate the robot's base forward or backward.",
                    "May rotate the robot's base according to the angular command.",
                    "Combined linear and angular input may produce a curved path.",
                ),
                feedback=(
                    CapabilityFeedback(
                        name="firmware_command_acknowledgement",
                        description="Firmware response to a DRIVE command.",
                        evidence_kind="command_acknowledgement",
                        supports=("The firmware accepted the requested motor output command.",),
                        limitations=(
                            "Does not measure wheel rotation or prove that the robot physically moved.",
                            "Does not establish that the requested path or displacement occurred.",
                        ),
                    ),
                    CapabilityFeedback(
                        name="motion_controller_state",
                        description="Current task state and commanded motion values from MotionController.",
                        evidence_kind="controller_state",
                        supports=(
                            "Reports whether the controller considers motion idle, running, queued, completed, stopped, or errored.",
                            "Reports the normalized command values held by the controller.",
                        ),
                        limitations=(
                            "Controller state and commanded values are not independent physical-motion measurements.",
                        ),
                    ),
                ),
                implementation_ref="MovementTools.controller.move",
            ),
            availability_provider=self._drive_capability_availability,
        )

        self.capability_registry.register(
            CapabilityDescriptor(
                identifier="locomotion.stop_base",
                name="Stop differential-drive base",
                kind="actuator",
                interaction_mode="command",
                domain="locomotion",
                description=(
                    "Request zero motor output through the shared MotionController "
                    "and cancel its active timed command or movement sequence."
                ),
                inputs=(),
                outputs=(
                    CapabilityOutput("success", "boolean", "Whether the stop wrapper completed without raising an error."),
                    CapabilityOutput("state", "string", "MotionController state after the stop request."),
                    CapabilityOutput("command_acknowledged", "boolean", "Whether firmware acknowledged the stop request."),
                ),
                preconditions=(
                    "The shared MotionController is initialized and the drive interface is connected.",
                ),
                constraints=(
                    "Uses the same MotionController and drive interface as all other base commands.",
                    "The active MotionController has no SafetyGuard attached; this stop capability is not a safety-rated emergency-stop interlock.",
                    "A successful result means the stop command was acknowledged, not that wheel rotation was independently measured.",
                ),
                possible_effects=(
                    "Requests the base motors to stop.",
                    "Cancels the active timed movement or movement sequence owned by the controller.",
                ),
                feedback=(
                    CapabilityFeedback(
                        name="stop_acknowledgement",
                        description="Firmware acknowledgement of the STOP command.",
                        evidence_kind="command_acknowledgement",
                        supports=("The firmware acknowledged the stop request.",),
                        limitations=(
                            "Does not independently measure wheel speed or prove the base has physically come to rest.",
                        ),
                    ),
                ),
                implementation_ref="MovementTools.controller.stop",
            ),
            availability_provider=self._drive_capability_availability,
        )

        self.capability_registry.register(
            CapabilityDescriptor(
                identifier="state_feedback.motion_controller",
                name="Read motion-controller state",
                kind="state_feedback",
                interaction_mode="query",
                domain="locomotion",
                description=(
                    "Read the shared motion controller's task state and the "
                    "firmware-reported commanded motor outputs."
                ),
                inputs=(),
                outputs=(
                    CapabilityOutput("state", "string", "Motion task state."),
                    CapabilityOutput("mode", "string", "Motion task mode."),
                    CapabilityOutput("linear", "number", "Controller-held normalized linear command.", unit="normalized_command"),
                    CapabilityOutput("angular", "number", "Controller-held normalized angular command.", unit="normalized_command"),
                    CapabilityOutput("sequence_id", "string", "Active or most recent sequence identifier.", nullable=True),
                    CapabilityOutput("current_step", "integer", "Current movement sequence step index."),
                    CapabilityOutput("total_steps", "integer", "Total movement sequence steps."),
                    CapabilityOutput("last_error", "string", "Most recent controller error, if any.", nullable=True),
                    CapabilityOutput(
                        "hardware", "object", "Firmware-reported drive connection and commanded output status.",
                        properties=(
                            CapabilityOutput("connected", "boolean", "Whether the drive reports a live BLE connection."),
                            CapabilityOutput("left_output", "integer", "Firmware-commanded left motor output.", nullable=True, required=False),
                            CapabilityOutput("right_output", "integer", "Firmware-commanded right motor output.", nullable=True, required=False),
                            CapabilityOutput("watchdog_state", "string", "Firmware-reported watchdog state; semantics are defined by firmware.", nullable=True, required=False),
                            CapabilityOutput("linear", "number", "Simulated-drive normalized linear state.", unit="normalized_command", required=False),
                            CapabilityOutput("angular", "number", "Simulated-drive normalized angular state.", unit="normalized_command", required=False),
                            CapabilityOutput("feedback_type", "string", "Evidence type reported by the drive interface."),
                        ),
                    ),
                ),
                preconditions=(
                    "The shared MotionController has been initialized.",
                ),
                constraints=(
                    "Firmware status reports commanded motor output rather than encoder feedback.",
                    "A failed status request must be treated as unavailable evidence.",
                ),
                possible_effects=(
                    "Produces a status observation without intentionally changing the robot's physical state.",
                ),
                feedback=(
                    CapabilityFeedback(
                        name="controller_and_firmware_status",
                        description="Motion task state and firmware STATUS response.",
                        evidence_kind="controller_state",
                        supports=(
                            "Reports controller task state and mode.",
                            "When connected, reports firmware-commanded left and right motor output.",
                        ),
                        limitations=(
                            "Does not report measured wheel rotation, displacement, or velocity.",
                            "A status response is a point-in-time observation and may change immediately afterward.",
                        ),
                    ),
                ),
                implementation_ref="MovementTools.controller.get_status",
            ),
            availability_provider=self._drive_capability_availability,
        )

    def _drive_capability_availability(self):
        # Availability checks must not send a BLE STATUS command or wait on
        # transport I/O. Read the drive interface's cached connection state.
        connected = getattr(self.drive, "is_connected", None)
        if connected is True:
            return CapabilityAvailability("available")
        if connected is False:
            return CapabilityAvailability(
                "unavailable", "The active drive interface reports disconnected."
            )
        return CapabilityAvailability(
            "unknown", "The drive interface cannot report connection state without I/O."
        )

    def _register_tools(self, registry):
        registry.register(
            name="move_robot",
            description=(
                "Execute one physical movement command. Positive linear moves "
                "forward, negative linear reverses. Positive angular turns left "
                "in place when linear is zero; negative angular turns right. "
                "Duration is optional; if supplied it must be greater than zero. "
                "Use stop_robot to stop continuous movement."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "linear": {"type": "number", "minimum": -1, "maximum": 1},
                    "angular": {"type": "number", "minimum": -1, "maximum": 1},
                    "duration": {
                        "type": "number", "exclusiveMinimum": 0,
                        "description": "Optional duration in seconds; omit for continuous movement."
                    }
                },
                "required": ["linear", "angular"]
            },
            handler=self.move
        )
        registry.register(
            name="execute_movement_sequence",
            description=(
                "Execute a strict ordered list of movement steps asynchronously. "
                "Every step requires linear, angular, and positive duration in "
                "seconds. The next step starts only after the previous duration. "
                "A new movement command or stop_robot replaces/cancels the sequence."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": (
                            "Ordered movement steps. Each object has linear "
                            "(-1..1), angular (-1..1), and a finite positive duration in seconds."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "linear": {"type": "number"},
                                "angular": {"type": "number"},
                                "duration": {"type": "number"}
                            },
                            "required": ["linear", "angular", "duration"]
                        }
                    }
                },
                "required": ["steps"]
            },
            handler=self.execute_sequence
        )
        registry.register(
            name="stop_robot",
            description="Immediately stop motor output and cancel any active timed movement or sequence.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.stop
        )
        registry.register(
            name="get_motor_status",
            description=(
                "Read motion task state and firmware-reported motor output. "
                "Firmware output is commanded power, not measured wheel motion."
            ),
            parameters={"type": "object", "properties": {}, "required": []},
            handler=self.get_status
        )

    def move(self, linear, angular, duration=None):
        result = self._run(self.controller.move(linear, angular, duration))
        return {
            "success": True,
            **result,
            "status": "Command accepted by firmware; wheel movement is not independently measured."
        }

    def execute_sequence(self, steps):
        result = self._run(self.controller.execute_sequence(steps))
        return {
            **result,
            "status": "Sequence queued. Use get_motor_status to inspect progress."
        }

    def stop(self):
        result = self._run(self.controller.stop())
        return {"success": True, **result}

    def get_status(self):
        return self._run(self.controller.get_status())

    def shutdown(self):
        with self._lifecycle_lock:
            if self._closed:
                return
            try:
                self._run(self.controller.shutdown())
            finally:
                self._closed = True
                if self.loop.is_running():
                    self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join(timeout=3)
                if not self.thread.is_alive():
                    self.loop.close()
