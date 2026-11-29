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


def get_robot_status():
    return {
        "connected": True,
        "mode": "hardware",
        "motion": "managed by motor controller",
        "battery": "not available"
    }


def _register_unavailable_manipulation(capabilities):
    """Declare the absence of an integrated arm without advertising an ability."""
    capabilities.register(
        CapabilityDescriptor(
            identifier="manipulation.end_effector",
            name="End-effector actuation interface (not integrated)",
            kind="actuator",
            domain="manipulation",
            description=(
                "Unavailable placeholder: the active robot runtime does not "
                "register an arm, gripper, or end-effector controller. This entry "
                "records that absence and is not an executable capability."
            ),
            inputs=(),
            outputs=(
                CapabilityOutput("available", "boolean", "Whether an end-effector controller is registered."),
                CapabilityOutput("reason", "string", "Why manipulation is unavailable."),
            ),
            preconditions=(
                "A physical arm or gripper and its controller must be integrated into the active runtime.",
            ),
            constraints=(
                "This placeholder must never be dispatched as an action.",
                "No push, grasp, lift, carry, or object-manipulation operation is currently available.",
            ),
            possible_effects=(
                "No physical manipulation effect is available through the current runtime.",
            ),
            feedback=(
                CapabilityFeedback(
                    name="runtime_capability_inventory",
                    description="Presence or absence of a registered end-effector controller.",
                    evidence_kind="controller_state",
                    supports=("The active application has no registered end-effector controller.",),
                    limitations=(
                        "This does not prove that no disconnected or externally controlled arm hardware exists.",
                    ),
                ),
            ),
            implementation_ref="unavailable:not_registered",
        ),
        availability=CapabilityAvailability(
            "unavailable",
            "The active robot_chat runtime does not instantiate an arm, gripper, or end-effector controller.",
        ),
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

        registry.register(
            name="get_robot_status",
            description="Get the robot's current system status.",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            handler=get_robot_status
        )

        register_perception_tools(registry, runtime, capabilities)

        print("\nConnecting to motor controller...")

        movement_tools = MovementTools(
            registry, drive, capability_registry=capabilities
        )
        register_navigation_tools(registry, runtime, movement_tools)
        _register_unavailable_manipulation(capabilities)

        print("Motor controller connected.")

        provider = OllamaProvider(model="llama3.1:latest")
        autonomy = AutonomousTaskRunner(
            provider=provider,
            registry=registry,
            perception=runtime
        )
        autonomy.register_tools(registry)

        agent = RobotAgent(
            provider=provider,
            tool_registry=registry,
            max_tool_rounds=4,
            max_tool_calls=5,
            body_capabilities=capabilities,
        )

        voice_input = IpWebcamVoiceInput(
            audio_url=CAMERA_AUDIO_URL,
            model_path=VOICE_MODEL_PATH,
            wake_phrase=VOICE_WAKE_PHRASE,
        )
        conversation = RobotConversation(agent, voice_input=voice_input)

        print("\nAutonomous Robot initialized.")
        print("Camera input:", runtime.get_status())
        print("Motor connection: Online")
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
