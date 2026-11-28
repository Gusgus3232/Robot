
import json


class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register(self, name, description, parameters, handler):
        """Register an independent capability."""

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be a non-empty string.")

        if name in self.tools:
            raise ValueError(f"Tool '{name}' is already registered.")

        if not callable(handler):
            raise TypeError("Tool handler must be callable.")

        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be a JSON schema dictionary.")

        if parameters.get("type") != "object":
            raise ValueError("Parameters schema must have type 'object'.")

        self.tools[name] = {
            "description": description,
            "parameters": parameters,
            "handler": handler
        }

        print(f"Registered tool: {name}")

    def get_catalog(self):
        """Give the router descriptions of every available capability."""

        return [
            {
                "name": name,
                "description": tool["description"],
                "parameters": tool["parameters"]
            }
            for name, tool in self.tools.items()
        ]

    def get_schemas(self, allowed_tools=None):
        """Return Ollama-compatible schemas, optionally filtered."""

        schemas = []

        for name, tool in self.tools.items():
            if allowed_tools is not None and name not in allowed_tools:
                continue

            schemas.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"],
                    "parameters": tool["parameters"]
                }
            })

        return schemas

    def _validate_arguments(self, name, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        schema = self.tools[name]["parameters"]
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        for key in required:
            if key not in arguments:
                raise ValueError(f"Missing required argument: {key}")

        for key, value in arguments.items():
            if key not in properties:
                raise ValueError(f"Unexpected argument: {key}")

            expected_type = properties[key].get("type")

            if expected_type == "string" and not isinstance(value, str):
                raise ValueError(f"'{key}' must be a string.")

            if expected_type == "integer" and (
                not isinstance(value, int) or isinstance(value, bool)
            ):
                raise ValueError(f"'{key}' must be an integer.")

            if expected_type == "number" and (
                not isinstance(value, (int, float)) or isinstance(value, bool)
            ):
                raise ValueError(f"'{key}' must be a number.")

            if expected_type == "boolean" and not isinstance(value, bool):
                raise ValueError(f"'{key}' must be a boolean.")

            if expected_type == "array" and not isinstance(value, list):
                raise ValueError(f"'{key}' must be an array.")

            if expected_type == "object" and not isinstance(value, dict):
                raise ValueError(f"'{key}' must be an object.")

    def execute(self, name, arguments=None):
        if name not in self.tools:
            return {
                "success": False,
                "tool": name,
                "error": f"Unknown tool: {name}"
            }

        if arguments is None:
            arguments = {}

        try:
            self._validate_arguments(name, arguments)

            result = self.tools[name]["handler"](**arguments)

            # Ensure the result can be passed back to the LLM.
            json.dumps(result)

            return {
                "success": True,
                "tool": name,
                "result": result
            }

        except Exception as error:
            return {
                "success": False,
                "tool": name,
                "error": str(error)
            }

    def list_tools(self):
        return list(self.tools.keys())
