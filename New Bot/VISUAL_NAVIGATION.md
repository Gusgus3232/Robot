# AI-Directed Visual Navigation

Visual navigation is an autonomous goal task. The language model, not a
hard-coded follow/approach controller, chooses how to combine the robot's
existing perception and movement capabilities.

## Goal execution

Commands such as:

- "Follow the pillow."
- "Keep that person in view."
- "Go to the chair."
- "Find the shoe and move closer."

are handed to the autonomous task runner as natural-language goals. The runner
keeps the task active and repeatedly asks the AI to observe, evaluate, and
choose its next tool call until the goal is completed, safely abandoned, or
cancelled.

The AI can select among these independent capabilities:

- get_camera_status — camera and detector health
- describe_scene — Florence-2 scene description
- inspect_visual_input — open-vocabulary visual search using RT-DETR first
  and Florence-2 when needed
- start_object_tracking — acquire a named target and initialize the existing
  optical-flow tracker
- get_object_tracking — obtain the latest tracked position and apparent size
- stop_object_tracking / stop_all_object_tracking — release tracking sessions
- move_robot — issue a short movement pulse through the shared MotionController
- stop_robot — stop movement
- get_motor_status — inspect controller state

The AI decides whether to track, inspect the scene, reacquire a target, turn to
search, move toward a target, hold position, or stop. There is no separate
hard-coded follow_object or navigate_to_object behavior in the active tool
registry.

## Perception and relative distance

RT-DETR + ByteTrack remains the preferred detector for common objects.
Florence-2 is used when the fast detector cannot identify or reacquire the
requested target. The existing optical-flow tracker can maintain a target
between detector calls. Tracking results preserve the last known normalized
position and apparent size when the target temporarily leaves the frame, so the
AI can use that information when choosing a search direction.

Visual inspection and tracking report normalized image position and
apparent_size_ratio (the fraction of the image occupied by the target). This
is only a rough relative-proximity cue: object dimensions vary, so it is not a
metric distance measurement. The robot currently has no ultrasonic sensor or
depth camera.

## Movement and safety boundaries

- Every autonomous movement command is limited to a pulse of at most 0.40
  seconds. The AI must obtain a fresh visual observation before issuing its
  next movement command.
- Autonomous movement is blocked when the camera is unavailable or its latest
  frame is older than 1.5 seconds.
- Manual movement and explicit stop commands cancel the active autonomous task
  before taking control.
- All movement still passes through MovementTools and the shared
  MotionController. The autonomous runner does not access BLE or firmware
  directly.
- No ultrasonic obstacle protection is active yet. The AI must not claim
  ultrasonic readings or guaranteed collision avoidance.

Use a clear, open test area, supervise the robot, and keep an immediate
physical stop available. This is not a safety-rated navigation system.
