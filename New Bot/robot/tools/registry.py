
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

    def _normalize_arguments(self, name, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        properties = self.tools[name]["parameters"].get("properties", {})
        normalized = dict(arguments)
        for key, value in normalized.items():
            if properties.get(key, {}).get("type") == "array" and isinstance(value, str):
                try:
                    normalized[key] = json.loads(value)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"'{key}' is not a valid JSON array: {error}"
                    ) from error
        return normalized

    def _validate_value(self, value, schema, path):
        expected = schema.get("type")
        checks = {
            "string": lambda v: isinstance(v, str),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": lambda v: isinstance(v, bool),
            "object": lambda v: isinstance(v, dict),
            "array": lambda v: isinstance(v, list),
        }
        if expected in checks and not checks[expected](value):
            raise ValueError(f"'{path}' must be {expected}.")

        if expected == "object":
            properties = schema.get("properties", {})
            for required_key in schema.get("required", []):
                if required_key not in value:
                    raise ValueError(f"Missing required argument: {path}.{required_key}")
            for child_key, child_value in value.items():
                if child_key not in properties:
                    raise ValueError(f"Unexpected argument: {path}.{child_key}")
                self._validate_value(child_value, properties[child_key], f"{path}.{child_key}")

        if expected == "array" and schema.get("items"):
            for index, item in enumerate(value):
                self._validate_value(item, schema["items"], f"{path}[{index}]")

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

            self._validate_value(value, properties[key], key)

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
            arguments = self._normalize_arguments(name, arguments)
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
