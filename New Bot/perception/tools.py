
def register_perception_tools(registry, runtime):
    registry.register(
        name="get_camera_status",
        description=(
            "Inspect the current camera and observation pipeline status. "
            "Use when camera availability or sensor health matters."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        handler=runtime.get_status
    )

    registry.register(
        name="describe_scene",
        description=(
            "Analyze a current camera frame and return a detailed "
            "natural-language scene description. Use when visual "
            "understanding is needed."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": []
        },
        handler=runtime.describe_scene
    )

    registry.register(
        name="inspect_visual_input",
        description=(
            "Search the current camera image for visual content matching "
            "a natural-language instruction. Returns detected regions, "
            "labels, bounding boxes and coordinates. Can be used for "
            "open-vocabulary visual searches."
        ),
        parameters={
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "What visual content to look for."
                }
            },
            "required": ["instruction"]
        },
        handler=runtime.inspect_visual_input
    )
