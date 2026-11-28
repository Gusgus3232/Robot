
from intelligence.providers.ollama import OllamaProvider
from intelligence.agent import RobotAgent
from robot.tools.registry import ToolRegistry


def get_robot_status():
    """Return simulated robot status."""
    return {
        "connected": False,
        "mode": "simulation",
        "motion": "stopped",
        "battery": "not available"
    }


# Create the tool registry
registry = ToolRegistry()

registry.register(
    name="get_robot_status",
    description="Get the robot's current connection and motion status.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    handler=get_robot_status
)

# Connect the local LLM
provider = OllamaProvider(model="llama3.1:latest")

# Create the agent
agent = RobotAgent(
    provider=provider,
    tool_registry=registry
)

# Test tool calling
print("\nRobot Agent initialized.")
print("Asking the agent to check robot status...\n")

answer = agent.run(
    "Use the get_robot_status tool to check the robot's current status. "
    "Then explain the results to me."
)

print("\nROBOT AGENT RESPONSE:")
print(answer)
