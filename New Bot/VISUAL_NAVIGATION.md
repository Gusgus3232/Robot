# Visual Object Approach and Following

The camera-based navigation behaviors use the existing IP Webcam video stream and
the Florence-2 open-vocabulary detector.

## Install the optional vision dependencies

From the `New Bot` directory, run:

```powershell
python -m pip install -r requirements-vision.txt
```

The first visual command downloads the Florence-2 model from Hugging Face. It may
take several minutes and requires an internet connection. Later runs reuse the
local model cache.

## Voice commands

- "Hey robot, go to the red cup over there"
- "Hey robot, approach the chair"
- "Hey robot, follow the cat"
- "Hey robot, keep following the person"
- "Hey robot, stop"

Typed commands use the same parser and can be used for initial testing.

## Behavior

- **Approach** searches for the requested object, steers toward its image center,
  and stops when its bounding box reaches the configured image-area threshold.
- **Follow** continuously reacquires the requested object and maintains a visual
  spacing buffer. It is intentionally slower than approach.
- If the target is not detected, the robot stops immediately. Approach gives up
  after a short reacquisition window; follow keeps searching while stopped.
- If the detector identifies an obstacle in the forward image corridor, the
  robot stops. It does not attempt speculative obstacle-avoidance turns.
- A new visual task is rejected while another visual task is active. Say "stop"
  before starting a different target.

## Important limitations

This is monocular image-based navigation. Bounding-box size is only a rough
proximity cue; it is not a measured distance. The current camera does not provide
depth, wheel odometry, or a mapped free-space model. Object recognition can miss
or misclassify objects, especially under poor lighting, occlusion, motion blur,
or when the requested object is small.

Use a clear, open test area, low speed, and a soft/low-risk target. Supervise the
robot and keep an immediate physical stop available. Do not test near stairs,
people, pets, glass, fragile objects, or other hazards. Visual tracking is not a
safety-rated collision-avoidance system.
