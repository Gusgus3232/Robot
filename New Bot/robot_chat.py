from pathlib import Path

from intelligence.providers.ollama import OllamaProvider
from intelligence.agent import RobotAgent
from intelligence.autonomy import AutonomousTaskRunner
from intelligence.conversation import RobotConversation
from robot.tools.registry import ToolRegistry
from robot.core.capabilities import (
    CapabilityAvailability,
    CapabilityDescriptor,
    CapabilityFeedback,
    CapabilityOutput,
    CapabilityRegistry,
    SubsystemDescriptor,
)

from robot.hardware.drive import BleMakeblockDrive
from robot.tools.movement import MovementTools
from robot.tools.navigation import register_navigation_tools

from perception.runtime import PerceptionRuntime
from perception.tools import register_perception_tools
from voice_input import IpWebcamVoiceInput


CAMERA_URL = "http://192.168.0.85:8080/video"
CAMERA_AUDIO_URL = "http://192.168.0.85:8080/audio.wav"
VOICE_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "vosk-model-small-en-us-0.15"
)
VOICE_WAKE_PHRASE = "hey robot"


def _register_manipulation_subsystem(capabilities):
    """Record that the active runtime has no integrated arm or gripper."""
    capabilities.register_subsystem(
        SubsystemDescriptor(
            identifier="manipulation",
            name="Arm and end-effector subsystem",
            domain="manipulation",
            description=(
                "No arm, gripper, or end-effector controller is registered in "
                "the active robot runtime. Manipulation actions are unavailable."
            ),
        ),
        availability=CapabilityAvailability(
            "unavailable",
            "The active robot_chat runtime does not instantiate an arm, gripper, or end-effector controller.",
        ),
    )


def _register_motion_safety_subsystem(capabilities):
    """Record that the existing SafetyGuard is not wired into active motion."""
    capabilities.register_subsystem(
        SubsystemDescriptor(
            identifier="motion_safety_guard",
            name="Central motion safety guard",
            domain="safety",
            description=(
                "A SafetyGuard implementation exists in the repository, but "
                "the active MovementTools path constructs MotionController "
                "without attaching it. The active motion path therefore has "
                "no integrated SafetyGuard instance."
            ),
        ),
        availability=CapabilityAvailability(
            "unavailable",
            "Active MovementTools constructs MotionController(drive) without a SafetyGuard.",
        ),
    )


def _voice_capability_availability(voice_input):
    try:
        status = voice_input.get_status()
    except Exception as error:
        return CapabilityAvailability(
            "unknown",
            f"Speech-input status could not be read: {type(error).__name__}: {error}",
        )

    if not status.get("configured"):
        return CapabilityAvailability(
            "unavailable", "No IP Webcam audio URL is configured."
        )
    if not status.get("ffmpeg_available"):
        return CapabilityAvailability(
            "unavailable", "FFmpeg is not available on PATH."
        )
    if not status.get("vosk_available"):
        return CapabilityAvailability(
            "unavailable", "The Vosk speech-recognition package is unavailable."
        )
    if not status.get("listener_running"):
        return CapabilityAvailability(
            "unavailable", "The speech-input listener has not been started."
        )
    if status.get("stream_process_running"):
        return CapabilityAvailability("available")
    return CapabilityAvailability(
        "unknown",
        "The listener is active but the audio stream process is starting or reconnecting.",
    )


def _register_voice_capability(capabilities, voice_input):
    availability = lambda: _voice_capability_availability(voice_input)
    capabilities.register(
        CapabilityDescriptor(
            identifier="audio.speech_input",
            name="External speech input",
            kind="sensor",
            interaction_mode="event_stream",
            domain="audio",
            description=(
                "Transcribe spoken input from the configured IP Webcam audio "
                "stream using the local Vosk recognizer and deliver recognized "
                "text to the conversation interface."
            ),
            inputs=(),
            outputs=(
                CapabilityOutput(
                    "recognized_text",
                    "string",
                    "Speech transcript emitted to the conversation callback.",
                ),
            ),
            preconditions=(
                "An IP Webcam audio URL is configured.",
                "FFmpeg and the Vosk package are available.",
                "The speech listener and its audio stream process are running.",
            ),
            constraints=(
                "The current recognizer uses the configured English Vosk model and wake phrase.",
                "This interface transcribes speech; it does not classify arbitrary environmental sounds.",
                "The interface does not identify the speaker.",
            ),
            possible_effects=(
                "May emit recognized speech text to the conversation input callback.",
            ),
            feedback=(
                CapabilityFeedback(
                    name="speech_transcript",
                    description="Text recognized from the external microphone stream.",
                    evidence_kind="derived_observation",
                    supports=("Provides the words the speech recognizer interpreted from an audio segment.",),
                    limitations=(
                        "Speech recognition can omit, substitute, or mishear words.",
                        "A transcript does not prove speaker identity, intent, or that every spoken word was captured.",
                    ),
                ),
            ),
            implementation_ref="IpWebcamVoiceInput._stream_session",
        ),
        availability_provider=availability,
    )
    capabilities.register_subsystem(
        SubsystemDescriptor(
            identifier="audio_input",
            name="External IP Webcam microphone",
            domain="audio",
            description=(
                "Speech input is received from an external IP Webcam audio "
                "stream; it is not a microphone integrated directly into the base."
            ),
        ),
        availability_provider=availability,
    )


def build_robot():
    print("\nInitializing Autonomous Robot...")

    runtime = PerceptionRuntime(CAMERA_URL)
    drive = BleMakeblockDrive()
    movement_tools = None
    capabilities = CapabilityRegistry()

    try:
        print("\nStarting camera runtime...")

        try:
            runtime.start()
            print("Camera runtime online.")
        except Exception as error:
            print(f"Camera unavailable: {error}")
            print("Continuing without camera input.")

        registry = ToolRegistry()

        register_perception_tools(registry, runtime, capabilities)

        print("\nConnecting to motor controller...")

        movement_tools = MovementTools(
            registry, drive, capability_registry=capabilities
        )
        register_navigation_tools(registry, runtime, movement_tools)
        _register_manipulation_subsystem(capabilities)
        _register_motion_safety_subsystem(capabilities)

        print("Motor controller state:", drive.is_connected)

        provider = OllamaProvider(model="llama3.1:latest")
        autonomy = AutonomousTaskRunner(
            provider=provider,
            registry=registry,
            perception=runtime,
            body_capabilities=capabilities,
        )
        autonomy.register_tools(registry)

        voice_input = IpWebcamVoiceInput(
            audio_url=CAMERA_AUDIO_URL,
            model_path=VOICE_MODEL_PATH,
            wake_phrase=VOICE_WAKE_PHRASE,
        )
        _register_voice_capability(capabilities, voice_input)

        # This tool exposes the same authoritative registry used by the agent's
        # system context; it is not a second, hand-maintained hardware list.
        registry.register(
            name="get_body_inventory",
            description=(
                "Return the authoritative runtime body inventory, including "
                "registered capabilities, their live availability, and explicitly "
                "unavailable or unverified subsystems. Never infer absent hardware."
            ),
            parameters={"type": "object", "properties": {}, "required": []},
            handler=capabilities.snapshot,
        )

        agent = RobotAgent(
            provider=provider,
            tool_registry=registry,
            max_tool_rounds=4,
            max_tool_calls=5,
            body_capabilities=capabilities,
        )

        conversation = RobotConversation(agent, voice_input=voice_input)

        print("\nAutonomous Robot initialized.")
        print("Camera input:", runtime.get_status())
        print("Motor connection:", drive.is_connected)
        print("Registered tools:", registry.list_tools())
        print("Body capability catalog:", capabilities.to_json())

        return conversation, runtime, movement_tools, drive

    except Exception:
        if movement_tools is not None:
            movement_tools.shutdown()

        runtime.stop()
        raise


if __name__ == "__main__":
    runtime = None
    movement_tools = None

    try:
        robot, runtime, movement_tools, drive = build_robot()
        robot.start()

    except KeyboardInterrupt:
        print("\nRobot shutting down.")

    except Exception as error:
        print(f"\nInitialization error: {error}")

    finally:
        if "robot" in locals():
            try:
                robot.agent.tools.execute("stop_autonomous_task", {})
                robot.agent.tools.execute("stop_navigation", {})
            except Exception as error:
                print(f"Autonomous task shutdown warning: {error}")

        if movement_tools is not None:
            movement_tools.shutdown()

        if runtime is not None:
            runtime.stop()

        print("Robot shut down.")
