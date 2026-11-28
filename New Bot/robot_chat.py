
from intelligence.providers.ollama import OllamaProvider
from intelligence.agent import RobotAgent
from intelligence.conversation import RobotConversation
from robot.tools.registry import ToolRegistry

from robot.hardware.drive import BleMakeblockDrive
from robot.tools.movement import MovementTools

from perception.runtime import PerceptionRuntime
from perception.tools import register_perception_tools


CAMERA_URL = "http://192.168.0.85:8080/video"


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

        provider = OllamaProvider(
            model="llama3.1:latest"
        )

        agent = RobotAgent(
            provider=provider,
            tool_registry=registry,
            max_tool_rounds=8,
            max_tool_calls=12
        )

        conversation = RobotConversation(agent)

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
