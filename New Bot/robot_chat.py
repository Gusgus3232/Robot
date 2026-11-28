from pathlib import Path

from intelligence.providers.ollama import OllamaProvider
from intelligence.agent import RobotAgent
from intelligence.conversation import RobotConversation
from robot.tools.registry import ToolRegistry

from robot.hardware.drive import BleMakeblockDrive
from robot.tools.movement import MovementTools
from robot.tools.navigation import NavigationController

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


def build_robot():
    print("\nInitializing Autonomous Robot...")

    runtime = PerceptionRuntime(CAMERA_URL)
    drive = BleMakeblockDrive()
    movement_tools = None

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

        register_perception_tools(registry, runtime)

        print("\nConnecting to motor controller...")

        movement_tools = MovementTools(registry, drive)

        print("Motor controller connected.")

        navigation = NavigationController(
            perception=runtime,
            movement=movement_tools,
            close_area=0.12,
            follow_area=0.08,
            center_tolerance=0.15
        )

        registry.register(
            name="navigate_to_object",
            description=(
                "Goal-directed visual navigation. Use this when the user "
                "asks the robot to drive to, approach, or reach a visible "
                "object or person. Examples: drive to the books, go to the "
                "shoe, approach the chair. Navigation uses RT-DETR/ByteTrack "
                "for primary detection, the dedicated optical-flow tracker "
                "for continuous target tracking, and Florence-2 only when "
                "the fast detector cannot find or reacquire the target. "
                "It controls movement through the shared MotionController. "
                "Do not combine it with separate inspect_visual_input or "
                "move_robot calls for the same navigation task. Camera-based "
                "obstacle avoidance is not enabled."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "The object or person to reach."
                    },
                    "max_steps": {
                        "type": "integer",
                        "description": "Maximum navigation iterations."
                    }
                },
                "required": ["target"]
            },
            handler=navigation.navigate
        )

        def follow_object(target):
            return navigation.navigate(target, behavior="follow")

        registry.register(
            name="follow_object",
            description=(
                "Continuously follow a visible object or animal while maintaining "
                "a visual distance buffer. Use for requests such as 'follow the cat' "
                "or 'keep following that person'. Uses RT-DETR/ByteTrack first, "
                "dedicated optical-flow tracking between detections, and Florence-2 "
                "only as a fallback. Say stop to cancel. Camera-based obstacle "
                "avoidance is not enabled."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "The object or animal to follow."
                    }
                },
                "required": ["target"]
            },
            handler=follow_object
        )

        registry.register(
            name="stop_navigation",
            description="Cancel the active visual approach or follow task and stop the motors.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=navigation.stop
        )

        registry.register(
            name="get_navigation_status",
            description="Get the current visual navigation behavior, target, and tracking state.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=navigation.get_status
        )

        provider = OllamaProvider(model="llama3.1:latest")

        agent = RobotAgent(
            provider=provider,
            tool_registry=registry,
            max_tool_rounds=4,
            max_tool_calls=5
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
        if movement_tools is not None:
            movement_tools.shutdown()

        if runtime is not None:
            runtime.stop()

        print("Robot shut down.")
