# Robot

A wheeled robot controlled by a local Ollama model, with camera-based perception and a shared motor controller.

## Run

From this directory:

```powershell
python robot_chat.py
```

Install the base dependencies with `python -m pip install -r requirements.txt`. Vision dependencies are separate; use `requirements-vision.txt` or the AMD ROCm file for the matching GPU environment. See [YOLOE_SETUP.md](YOLOE_SETUP.md) for the vision setup and [VOICE_INPUT.md](VOICE_INPUT.md) for optional phone-microphone input.

## How it works

- `robot_chat.py` is the application entry point.
- `intelligence/` handles conversation, model calls, tool selection, and autonomous goal execution.
- `perception/` provides camera frames, YOLOE detections, tracking, and scene queries.
- `robot/core/` defines body capabilities and owns motion control.
- `robot/hardware/` contains the BLE drive interface.
- `robot/tools/` exposes perception and movement operations to the agent.

The model decides what to do. Controllers execute bounded, validated operations. A command acknowledgement is not proof that the robot physically moved or achieved a goal.

## Current limits

- The active body inventory is the source of truth. Unregistered hardware is unknown.
- The base is wheeled; no arm or gripper is integrated.
- Visual size is not metric distance. There is no verified wheel odometry or contact/force feedback.
- Camera observations can become stale; stale observations must not be used as current scene evidence.
- Physical behavior still requires supervised testing on the robot. Software tests do not establish physical correctness.

## Checks

Run the focused software tests from this directory:

```powershell
python -m unittest capabilities_test body_capability_integration_test voice_input_status_test hardware_truth_test
```

For supervised low-speed drive diagnostics, use `motor_test.py` with the robot secured and clear of obstacles. For camera/detector diagnostics, use `vision_test.py` or `yoloe_smoke_test.py`.

Do not add a second motor-control path or task-specific hardcoded goal handlers. Keep changes small and verify them against the active runtime.
