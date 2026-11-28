
from intelligence.providers.ollama import OllamaProvider
from intelligence.agent import RobotAgent
from intelligence.conversation import RobotConversation
from robot.tools.registry import ToolRegistry

from robot.hardware.drive import BleMakeblockDrive
from robot.tools.movement import MovementTools
from robot.tools.navigation import NavigationController

from perception.runtime import PerceptionRuntime
from perception.tools import register_perception_tools


CAMERA_URL = "http://192.168.0.85:8080/video"


def get_robot_status(movement=None):
    motor_status = movement.get_status() if movement is not None else {
        "connected": False,
        "movement_owner": None
    }
    owner = motor_status.get("movement_owner")
    return {
        "connected": motor_status.get("connected", False),
        "mode": "hardware",
        "motion": "stopped" if owner is None else f"controlled by {owner}",
        "movement_owner": owner,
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
        registry.tools["get_robot_status"]["handler"] = (
            lambda: get_robot_status(movement_tools)
        )

        # Create the spatial navigation system.
        navigation = NavigationController(
            perception=runtime,
            movement=movement_tools,
            close_area=0.12,
            center_tolerance=0.15,
            max_steps=None
        )

        def stop_all_motion():
            try:
                navigation.stop()
            except Exception as error:
                print(f"[STOP] Navigation cancellation reported: {error}")
            return movement_tools.stop()

        registry.tools["stop_robot"]["handler"] = stop_all_motion

        registry.register(
            name="get_navigation_status",
            description="Get the current autonomous navigation state, target visibility, and last navigation error.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=navigation.get_status
        )

        registry.register(
            name="navigate_to_object",
            description=(
                "Goal-directed visual navigation. Use this when the user "
                "asks the robot to drive to, approach, or reach a visible "
                "object or person. Examples: drive to the books, go to the "
                "shoe, approach the chair. This tool handles repeated "
                "perception, spatial observations, local obstacle checks, "
                "movement, and replanning internally. Do not combine it "
                "with separate inspect_visual_input or move_robot calls "
                "for the same navigation task. It reports whether visual "
                "proximity was achieved or navigation was blocked."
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
