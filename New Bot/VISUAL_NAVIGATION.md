# Visual Object Approach and Following

Visual navigation uses the live IP Webcam stream and the three existing vision
components. It does not introduce a second motor-control path.

## Recognition and tracking order

1. **RT-DETR + ByteTrack** runs continuously in the background. It is the
   first-choice detector for common objects such as cups, chairs, cats, and
   people. Color words such as "red cup" are checked against the detected
   object's image region.
2. **FlowObjectTracker** is initialized on the selected object and tracks its
   visual features between detector updates. This keeps the same physical
   target selected without running a large recognition model on every frame.
3. **Florence-2** is loaded lazily and called only when RT-DETR cannot find the
   requested target, or a later fast reacquisition fails. It is not the
   per-frame tracker.

The fast detector must initialize successfully before navigation is allowed to
move. If it fails to load, navigation refuses to move rather than operating
without the fast obstacle-detection path.

## Install the vision dependencies

From the `New Bot` directory, run:

```powershell
python -m pip install -r requirements-vision.txt
```

RT-DETR weights are downloaded by Ultralytics on first startup if they are not
already cached. Florence-2 model files are downloaded from Hugging Face only
when a target requires the fallback. Both are cached for later runs.

## Voice commands

- "Hey robot, go to the red cup over there"
- "Hey robot, approach the chair"
- "Hey robot, follow the cat"
- "Hey robot, keep following the person"
- "Hey robot, stop"

Typed commands use the same command parser.

## Movement ownership and cancellation

Every visual movement pulse goes through
`MovementTools.move(linear, angular, duration=0.35)`, which uses the existing
`MotionController`. Stops go through `MovementTools.stop()`. Visual navigation
does not access BLE, the drive interface, or firmware directly.

Each pulse is time-bounded. The controller automatically stops the pulse while
the next visual observation is processed. Manual movement, a movement sequence,
or an explicit stop cancels visual navigation first. A cancelled navigation
worker is prevented from issuing later commands or stopping a newer manual
command.

## Behavior and limitations

- **Approach** steers toward the target and stops when its bounding box reaches
  the configured image-area threshold.
- **Follow** maintains a visual spacing buffer and continues tracking as the
  target moves.
- If tracking is lost, the robot stops while attempting reacquisition. RT-DETR
  is tried first; Florence-2 is retried only if needed.
- If the fast detector sees an obstacle in the forward image corridor, the
  robot stops. It does not attempt speculative obstacle-avoidance turns.
- Bounding-box size is only a rough proximity cue, not a measured distance.
  The system has no depth camera, wheel odometry, or mapped free-space model.
- Object detection and optical flow can fail under occlusion, poor lighting,
  motion blur, or on objects with few visual features.

Use a clear, open test area, low speed, and a soft/low-risk target. Supervise the
robot and keep an immediate physical stop available. Do not test near stairs,
people, pets, glass, fragile objects, or other hazards. This is not a
safety-rated collision-avoidance system.
