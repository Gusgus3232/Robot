# AI-Directed Visual Navigation

Visual navigation is an autonomous goal task. The language model, not a
hard-coded follow/approach controller, chooses how to combine the robot's
perception and movement capabilities.

## Goal execution

Commands such as:

- "Follow the pillow."
- "Keep that person in view."
- "Go to the chair."
- "Find the shoe and move closer."

are handed to the autonomous task runner as natural-language goals. For a
single, clear follow/approach/drive-to target, the runner immediately starts
the existing closed-loop navigation adapter without waiting for an initial
LLM planner request. This removes planner latency from the prompt-to-motor
critical path. Compound or ambiguous goals still use the full AI planning
loop, so the planner retains control when interpretation or tool choice is
actually needed. Once the navigation adapter owns a clear target goal, it
handles continuous steering and reacquisition directly; the planner is not
repeatedly called while that controller is active.

The AI can select among these capabilities:

- get_camera_status — camera and YOLOE detector health
- describe_scene — inventory of objects currently detected by YOLOE
- inspect_visual_input — search the latest YOLOE detections by object/category
- start_object_tracking — acquire a visible target and open a ByteTrack-backed session
- get_object_tracking — read the latest bounding box and apparent size for that session
- stop_object_tracking / stop_all_object_tracking — release tracking sessions
- move_robot — issue a short movement pulse through the shared MotionController
- stop_robot — stop movement
- get_motor_status — inspect controller state
- drive_toward_target — closed-loop visual approach or persistent follow
- search_for_target — bounded in-place visual search; stops when the target is found

The AI should classify the requested outcome before choosing tools: simple
single-target navigation, persistent following, multi-object spatial tasks,
contact interaction, avoidance, or terrain traversal. Compound tasks require
separate inspection of each relevant object and visual verification of the
requested relationship; reaching one object is not proof that a multi-object
goal is complete.

The AI decides whether to inspect detections, track, search, approach, follow,
hold position, or stop. Search is a configurable capability rather than a fixed
spin: by default it uses a 14-second active-rotation budget, short rotation pulses,
and a fresh post-stop YOLOE frame after each pulse. It reverses sweep direction
periodically so it does not spend the entire search rotating one way. The AI can
choose a 4-to-30-second active search budget and an initial direction of learned,
left, or right. It never drives forward while searching.

During tracking, navigation remembers the target's last horizontal image bearing
and integrates its own commanded turns. When the same ByteTrack identity remains
visible during a turn, it learns how that turn changes the target's image position.
After a dropout, the predicted image bearing guides the initial reacquisition
direction; the sweep then checks both directions. This is a relative, open-loop
estimate based on commanded motion and visual observations, not measured heading
or wheel odometry. The drive_toward_target controller uses the same adaptive
search when the target is initially absent or is lost. After a standalone search,
the AI receives the detection and chooses the next action.

### Color-aware visual queries and physical affordances

inspect_visual_input accepts color-aware queries such as 'yellow objects',
'yellow ball', or 'blue cup'. Color filtering checks HSV pixels inside YOLOE
detection boxes/masks for red, orange, yellow, green, blue, purple, black, and
white. YOLOE must still detect the object's category first; this is an approximate
image-color filter, not a general-purpose color segmentation system.

The planner should inspect all relevant entities before multi-object tasks. A
request to push a lightweight ball toward a visible opening is a cautious,
visually monitored contact task: the robot can only use brief wheel-movement
pulses and camera observations, with no force or contact feedback. It must verify
the object's movement rather than treating arrival at the object as success.

The current platform is wheeled and camera-only. It has no legs, arm, gripper,
force/contact sensor, depth camera, or obstacle-ranging sensor. Climbing over
obstacles, jumping, lifting, and grasping are unsupported; the planner must not
attempt to simulate those actions by ramming an obstacle. Avoidance can only be
based on currently visible detections and conservative short movements, not
guaranteed obstacle-free path planning.

## YOLOE + ByteTrack perception

Text-prompted YOLOE is the sole object detector. ByteTrack assigns
and maintains per-object track IDs, and navigation reads the newest detector
bounding box directly on each control iteration. Optical-flow tracking and
Florence-2 fallback inference have been removed from the active perception
pipeline.

If a target drops out, the robot briefly tolerates missed detections, stops
forward movement, and performs an adaptive, frame-stepped in-place search using the last-seen
bearing and learned turn response when available. It tries to reacquire the same object using its ByteTrack ID or the
last bounding-box overlap/position. It does not silently switch to a different
same-class object when the candidate is spatially inconsistent. If YOLOE does
not recognize an object after the search, navigation stops and reports failure
rather than invoking a slower secondary model.

Visual inspection and tracking report normalized image position and
apparent_size_ratio (the fraction of the image occupied by the target). This
is only a rough relative-proximity cue: object dimensions vary, so it is not a
metric distance measurement. The robot currently has no ultrasonic sensor or
depth camera.

## Movement and safety boundaries

- Visual-navigation turn response is doubled: the angular command cap is
  0.50 (previously 0.25) and the proportional steering gain is 1.8
  (previously 0.9). Steering smoothing and deadband remain unchanged.
- Every autonomous movement command is limited to a pulse of at most 0.40
  seconds. The AI must obtain a fresh visual observation before issuing its
  next movement command.
- Autonomous navigation stops when camera frames are older than 1.5 seconds
  or YOLOE detections are older than 1.0 second.
- Manual movement and explicit stop commands cancel the active autonomous task
  before taking control.
- All movement still passes through MovementTools and the shared
  MotionController. The autonomous runner does not access BLE or firmware
  directly.
- No ultrasonic obstacle protection is active yet. The AI must not claim
  ultrasonic readings or guaranteed collision avoidance.

Use a clear, open test area, supervise the robot, and keep an immediate
physical stop available. This is not a safety-rated navigation system.
