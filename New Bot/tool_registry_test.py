
from robot.tools.registry import ToolRegistry


def get_robot_status():
    """Temporary simulated status; does not connect to hardware."""
    return {
        "connected": False,
        "mode": "simulation",
        "motion": "stopped",
        "message": "Registry test successful."
    }


registry = ToolRegistry()

registry.register(
    name="get_robot_status",
    description="Get the robots current connection and motion status.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    handler=get_robot_status
)

print("\nAvailable tools:")
print(registry.list_tools())

print("\nOllama tool definitions:")
print(registry.get_schemas())

print("\nExecuting test tool:")
result = registry.execute("get_robot_status")
print(result)
