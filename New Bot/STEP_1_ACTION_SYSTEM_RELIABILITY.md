# Step 1 — Make the Existing Action System Dependable

**Status:** Planning only — no implementation changes made  
**Target branch:** `yoloe-perception`  
**Scope:** Reliability of the existing physical action and autonomous goal-execution path  
**Out of scope:** New robot capabilities, new perception models, arm support, persistent learning/memory, spatial mapping, and architectural rewrites

---

## 1. Objective

Before adding more capabilities, make the robot's current physical action system dependable.

For every physical goal, the system must be able to:

1. Understand whether the request requires a physical action.
2. Confirm that the hardware and observations needed for that action are available.
3. Give one controller clear ownership of the motors.
4. Execute within explicit limits.
5. Monitor the action and detect loss of progress or unreliable feedback.
6. Stop or cancel predictably when requested or when conditions become unsafe.
7. Distinguish command acceptance from actual physical success.
8. Report the real outcome rather than an assumed outcome.

The intended result is not a robot that never fails. It is a robot whose failures are bounded, observable, recoverable where appropriate, and reported honestly.

## 2. Ground rules

- Preserve the current YOLOE + ByteTrack perception pipeline.
- Preserve the current BLE driver and Makeblock firmware protocol unless a demonstrated defect requires a narrowly scoped change.
- Preserve the existing `MotionController`, `MovementTools`, `NavigationController`, `AutonomousTaskRunner`, `RobotAgent`, and `ToolRouter` architecture where possible.
- Do not create a second motor-control path.
- Do not let the language model bypass the hardware driver or deterministic execution constraints.
- Do not treat a successful BLE/firmware acknowledgement as proof that the wheels physically moved.
- Do not treat a task being started, a sequence being queued, or a command being accepted as goal completion.
- Do not invent sensor feedback. The current drive status reports commanded motor output, not encoder-measured wheel movement.
- Keep ordinary conversation working; reliability work must not turn every utterance into a physical task.
- No broad rewrites or speculative new modules. Each implementation change must have a specific defect, a small patch, and an acceptance test.
- **Do not add or reinstate a 200 ms watchdog.** This plan does not propose one.
- Physical testing is required before any change is called complete.

## 3. Current implementation baseline

The following observations are from the `yoloe-perception` branch at the commit inspected for this plan. They describe the current source, not claims that every behavior has been physically tested.

### Active startup and wiring

`New Bot/robot_chat.py` builds the active application:

- Starts `PerceptionRuntime`.
- Creates `BleMakeblockDrive`.
- Creates `MovementTools`, which creates and connects a `MotionController`.
- Registers navigation and perception tools.
- Creates `AutonomousTaskRunner`.
- Creates `RobotAgent` and the voice/typed conversation interface.

This is the path Step 1 must improve. The separate `main.py` path must not be mistaken for the active voice application's motion path.

### Motion controller

`New Bot/robot/core/motion.py` is the shared asynchronous motor controller. It owns direct commands, timed commands, movement sequences, cancellation generations, status and shutdown.

It accepts an optional `safety_guard`, but the active `MovementTools` constructor currently creates it as `MotionController(drive)`. Therefore, the existing `SafetyGuard` is not currently connected to the active voice application's motion controller.

### Movement tools

`New Bot/robot/tools/movement.py` exposes:

- `move_robot`
- `execute_movement_sequence`
- `stop_robot`
- `get_motor_status`

A direct move without a duration is continuous until another command or stop replaces it. The autonomous runner applies its own short-duration limit to its direct `move_robot` calls, but that restriction is not automatically applied to every other caller of the movement API.

The movement wrapper reports that a command was accepted by firmware and explicitly notes that wheel movement is not independently measured. Sequence execution is asynchronous and reports that it was queued.

### Navigation

`New Bot/robot/tools/navigation.py` runs visual navigation in a background worker and sends continuous commands through the shared `MovementTools` / `MotionController`.

It already checks camera and detector freshness, handles target loss, performs bounded in-place search, and exposes navigation status and cancellation.

However, `NavigationController` has a `max_steps` option whose default is `None`. The active registration path does not supply a step limit. Its navigation loop can therefore continue for an unbounded number of control iterations if the task never reaches a terminal condition. Persistent following is intentionally allowed to continue, so the fix must distinguish a legitimate ongoing follow from an approach task that is failing to make progress.

The navigation controller uses continuous motor commands. The autonomous runner's 0.40-second limit for direct `move_robot` calls does not itself bound those navigation commands.

### Autonomous task runner

`New Bot/intelligence/autonomy.py` repeatedly asks the model to choose tools, executes selected tools, appends tool results to the planner conversation, and supervises task status.

Existing safeguards include:

- Generation-based cancellation.
- A motion lock around direct autonomous movement.
- Camera freshness checks.
- A fresh visual observation requirement between direct movement pulses.
- A cap on tool calls per planner decision.
- Rejection of repeated tracker polling without a new decision.
- Checks preventing premature completion while navigation remains active.
- Cleanup of navigation and tracking when tasks end.

This is a useful foundation. Step 1 should strengthen the execution boundaries and failure handling rather than replace this loop.

### Hardware acknowledgement and status

`New Bot/robot/hardware/drive.py` waits for firmware replies to BLE commands. This is stronger than treating a successful GATT write as success.

The firmware's `DRIVE` response confirms that the command was accepted. The `STATUS` response reports the current commanded left/right motor outputs. Neither response measures actual wheel rotation or proves that the robot moved as intended.

### Status accuracy issue

The active `get_robot_status()` in `robot_chat.py` currently returns `connected: True` and `mode: hardware` as fixed values. It does not query the live BLE connection. This can tell the AI that the robot is connected when it is not.

The startup log also prints a fixed "Motor connection: Online" message after construction. Startup success is useful evidence that connection setup completed, but it is not a live connection monitor.

### Safety guard

`New Bot/robot/safety/guard.py` exists and can clamp linear/angular values, reject stale command timestamps, and return a zero command when its emergency-stop flag is set. It is not wired into the active voice application's `MotionController`.

The first task is not to blindly attach it and assume the whole system is safe. We must define where validation occurs, how stop state is enforced, and how every motion path is covered.

---

## 4. Work breakdown

Implement these work packages in order. Each package should be a separate, reviewable change with its own tests. Do not combine them into a large rewrite.

## WP0 — Establish a repeatable baseline

**Purpose:** Know exactly what works before changing the action path.

Tasks:

1. Confirm the application entry point used for normal voice operation is `New Bot/robot_chat.py`.
2. Record the current branch and commit before implementation.
3. Run the existing import/startup and relevant test scripts without moving the robot.
4. Verify camera startup, BLE connection/handshake, motor status query, and clean shutdown separately.
5. Record current behavior for:
   - Direct timed movement.
   - Direct continuous movement followed by stop.
   - A short visual approach.
   - A persistent follow.
   - A target disappearing during navigation.
   - Cancelling an autonomous goal.
   - Replacing one active goal with another.
6. Record any pre-existing failures before making changes.

**Deliverable:** A short baseline test record. No code change should be made to "fix" an issue until the baseline establishes that it is reproducible.

**Acceptance:** We can distinguish existing defects from regressions introduced by later work.

## WP1 — Make robot and subsystem status truthful

**Purpose:** Ensure the AI bases decisions on actual hardware and sensor state.

Tasks:

1. Replace fixed connection claims in `get_robot_status()` with live status from the active drive controller.
2. Include camera runtime health and freshness using the existing perception status API.
3. Report motor-controller state separately from BLE connection state.
4. Clearly distinguish:
   - BLE connected.
   - Firmware command acknowledged.
   - Current commanded motor outputs.
   - Motion task state (idle, running, sequence, stopped, error).
   - Actual measured wheel movement (currently unavailable).
5. Report unavailable battery information as unavailable; do not invent a value.
6. Make status failures explicit. A failed status query must not silently become "connected".
7. Avoid adding a new status subsystem if the existing controller/runtime APIs can provide the information.

**Acceptance tests:**

- With BLE disconnected, status says disconnected.
- With BLE connected, status says connected only after the real connection/handshake succeeds.
- If the BLE link drops after startup, the next status query reports the loss.
- If the camera stops or frames become stale, camera health reports that state.
- Motor output is labelled as commanded output, never measured wheel movement.
- Missing battery telemetry is reported as unavailable.

## WP2 — Establish one enforceable motion boundary

**Purpose:** Ensure every physical motor command passes through the same deterministic validation and ownership rules.

Tasks:

1. Map every active route to the motors:
   - `move_robot`.
   - `execute_movement_sequence`.
   - `drive_toward_target` / navigation worker.
   - `stop_robot`.
   - Autonomous-task cancellation and shutdown.
2. Confirm all routes use the same `MotionController` instance and shared drive.
3. Define one central validation policy for:
   - Finite numeric values.
   - Linear/angular output bounds.
   - Duration bounds where a duration is applicable.
   - Sequence length and per-step duration.
   - Emergency-stop state.
   - Controller availability and shutdown state.
4. Decide how the existing `SafetyGuard` should be integrated. Prefer using the existing guard if it can enforce the agreed policy cleanly; do not create a competing guard.
5. Ensure the guard is checked for both direct movement and sequence steps, not only one entry point.
6. Ensure navigation cannot bypass the same policy simply because it runs in a background thread.
7. Make stop/cancel take precedence over new movement requests.
8. Preserve one authoritative owner for motor commands. Do not let the LLM, navigation worker and sequence worker independently write to BLE.
9. Define and test what happens if a stop command cannot reach the firmware because BLE is disconnected. The software must report the failure honestly; it must not claim the motors stopped.

**Important distinction:** The central motion boundary is a software enforcement layer, not a safety-rated emergency-stop circuit. Keep a physical means of stopping the robot available during tests.

**Acceptance tests:**

- Invalid, NaN, infinite and out-of-range values are rejected or safely bounded according to the agreed policy.
- Every route is subject to the same limits.
- An active sequence cannot continue after stop has taken ownership.
- Navigation cannot issue a stale command after cancellation or handoff.
- A disconnected drive produces an explicit stop failure, not a false success.
- No code path sends motor commands directly around the shared controller.

## WP3 — Bound navigation and detect lack of progress

**Purpose:** Prevent one-time goals from running indefinitely while preserving intentional persistent following.

Tasks:

1. Separate navigation goal types:
   - One-time approach / reach.
   - Persistent follow / maintain-relative-position.
   - Search-only.
2. For one-time approach, define a maximum task duration or control-step budget.
3. Add a progress check based only on evidence the robot actually has:
   - Whether the target remains detected.
   - Whether the target's horizontal image position is moving toward the steering deadband.
   - Whether apparent target area changes in a way consistent with approach.
   - Whether target reacquisition succeeds.
4. Do not treat apparent image area as metric distance.
5. Define a no-progress interval and response. The response should be: stop, take a fresh observation, allow a bounded re-plan/recovery attempt if appropriate, then terminate with a clear reason.
6. Preserve persistent follow as an ongoing task while the user wants it, but stop on stale perception, controller errors, repeated lack of reliable observations, cancellation, or other defined safety conditions.
7. Keep search bounded. Search-only must end with a found/not-found result.
8. Expose meaningful terminal reasons in navigation status, such as:
   - `arrived`
   - `target_not_found`
   - `target_lost`
   - `no_progress`
   - `time_limit`
   - `step_limit`
   - `camera_stale`
   - `motor_error`
   - `stopped`
9. Ensure the autonomous runner interprets those terminal states consistently.

**Acceptance tests:**

- A visible target that can be approached reaches a terminal `arrived` state.
- A target that never gets closer cannot cause an approach task to run forever.
- A target that disappears causes bounded stop/reacquisition behavior and then a truthful terminal result.
- A search ends within its configured budget.
- A follow task remains active while healthy and is not incorrectly marked complete merely because it is temporarily holding position.
- Stale camera or detector data stops movement.
- No-progress termination does not claim arrival.

## WP4 — Make cancellation, replacement and shutdown deterministic

**Purpose:** Ensure an old task cannot regain motor control after a stop or a newer task takes over.

Tasks:

1. Trace the lifecycle and ownership handoff among:
   - AutonomousTaskRunner.
   - NavigationController.
   - MotionController.
   - MovementTools.
2. Define command priority:
   1. Explicit stop / emergency stop.
   2. Shutdown.
   3. User-requested replacement of an active goal.
   4. Current task's actions.
3. Confirm generation tokens are checked immediately before motor dispatch, not only before planning.
4. Ensure cancellation invalidates old work before waiting for locks.
5. Ensure old worker cleanup cannot stop or overwrite a newer task's state.
6. Ensure navigation, sequences and direct movement all receive cancellation consistently.
7. Ensure shutdown attempts a stop, reports if the stop failed, disconnects cleanly, and does not leave background workers running.
8. Avoid blocking the conversation interface indefinitely while waiting for a background task. Expose status and cancellation clearly.

**Acceptance tests:**

- Stop during direct movement.
- Stop during a sequence.
- Stop during visual navigation.
- Replace an active navigation goal with a different goal.
- Cancel while a worker is waiting to acquire the motion lock.
- Shutdown while idle and while active.
- After each case, verify that no old worker sends another motor command.
- Verify the final task status belongs to the newest task, not an obsolete worker.

## WP5 — Make action results and goal completion unambiguous

**Purpose:** Prevent the AI from confusing dispatch, execution, observation and success.

Use explicit result meanings:

| Result concept | What it proves |
|---|---|
| `accepted` | The controller accepted the request |
| `acknowledged` | Firmware acknowledged the command |
| `running` | A task is still executing |
| `queued` | A sequence was accepted for later execution |
| `stopped` | The stop operation was acknowledged |
| `completed` | The controller reached its own successful terminal state |
| `verified` | Fresh sensor evidence supports the requested physical outcome |

Tasks:

1. Review the result shape returned by every movement/navigation tool.
2. Keep firmware acknowledgement separate from physical verification.
3. Make asynchronous sequence results expose their sequence ID and current state.
4. Make autonomous task status expose the current goal, current phase, last action, last result, and terminal reason.
5. Ensure tool failures are passed back to the planner with the actual error.
6. Ensure the planner cannot declare a physical goal complete solely because a movement command succeeded.
7. Require fresh perception or other appropriate evidence before claiming a visually verifiable goal succeeded.
8. If the available sensors cannot verify the requested outcome, report that limitation rather than claiming success.

**Acceptance tests:**

- A successful BLE acknowledgement alone never becomes "the robot reached the target".
- A queued sequence is not reported as completed.
- A completed movement sequence is not automatically treated as completion of the user's larger goal.
- A goal that lacks verification evidence ends as unverified/aborted, not successful.
- A firmware or BLE error reaches the user-facing result accurately.

## WP6 — Add focused automated regression tests

**Purpose:** Catch control-flow and cancellation regressions without requiring the physical robot for every test.

Build tests around the existing classes and use a fake/mock drive and controlled fake perception where appropriate.

Minimum coverage:

- Motion input validation and clamping.
- Timed movement completion and stop.
- Sequence ordering, completion, failure and cancellation.
- Safety guard behavior and proof that every motion route uses it.
- Navigation step/time limits.
- Navigation no-progress termination.
- Stale camera and stale detector behavior.
- Target loss and reacquisition termination.
- Autonomous runner cancellation and generation invalidation.
- Navigation/direct-motion ownership handoff.
- New-goal replacement.
- Shutdown and cleanup.
- Honest status and result semantics.

Tests must be deterministic. Avoid arbitrary sleeps where events, fake clocks or controlled worker synchronization can be used.

**Acceptance:** The focused suite passes before and after each implementation package. Existing standalone test scripts remain usable.

## WP7 — Physical verification

**Purpose:** Confirm the software behavior matches the actual robot.

Physical tests must be staged. Use an open, clear area, low initial speed, close supervision, and an immediately accessible physical stop.

Suggested sequence:

1. Start with wheels safely lifted or otherwise mechanically prevented from moving the robot across the floor. Confirm connection, status, low-output command, stop and disconnect.
2. Put the robot on the floor in a clear area. Test a very short low-speed forward pulse and stop.
3. Test reverse and turns at low speed.
4. Test a short timed sequence and interrupt it with stop.
5. Test a simple visible-target approach.
6. Test target loss during approach.
7. Test camera interruption during movement.
8. Test persistent follow, temporary target loss, and user cancellation.
9. Test replacing an active goal with a new goal.
10. Test shutdown during an active task.

For every test, record:
- Requested action.
- Reported software state.
- Firmware acknowledgement or error.
- Observed physical behavior.
- Whether the robot stopped when expected.
- Any mismatch between reported and observed behavior.

Do not call a feature physically verified based only on logs or simulated tests.

---

## 5. Implementation order and review gates

| Order | Work package | Gate before proceeding |
|---|---|---|
| 0 | Baseline | Current behavior and pre-existing failures recorded |
| 1 | Truthful status | Disconnection and stale perception are reported correctly |
| 2 | Shared motion boundary | Every motor route uses one enforceable controller |
| 3 | Bounded navigation | Approach/search terminate; follow remains intentional |
| 4 | Cancellation and shutdown | Old workers cannot regain control |
| 5 | Result semantics | Acknowledgement is never confused with physical success |
| 6 | Automated regression tests | Focused suite passes |
| 7 | Physical verification | Each relevant behavior passes on the real robot |

Each work package should be implemented as a small, independently reviewable change. If a change breaks a previously working behavior, stop and correct or revert that change before layering additional fixes on top.

## 6. Explicitly not part of Step 1

Do not use this milestone to:

- Add the robotic arm.
- Add generic low-level actuator experimentation.
- Add a new body/capability registry.
- Add persistent memory or skill learning.
- Add spatial maps.
- Replace YOLOE or ByteTrack.
- Add a new navigation stack.
- Rewrite the agent or autonomy runner.
- Add a second motor driver or parallel command path.
- Introduce a 200 ms watchdog.
- Claim safety certification or guaranteed obstacle avoidance.

Those are later milestones. Step 1 creates a dependable foundation for them.

## 7. Definition of done

Step 1 is complete only when all of the following are true:

- The robot reports live connection and sensor health truthfully.
- All physical motor commands pass through one shared, enforceable control boundary.
- Motion values and durations are validated consistently.
- Navigation cannot run an unbounded one-time approach without a progress/termination policy.
- Persistent follow remains possible without being confused with one-time approach.
- Stop, cancellation, goal replacement and shutdown reliably invalidate old work.
- A disconnected or failed stop is reported as a failure.
- Firmware acknowledgement, controller completion and sensor-verified goal success are distinct.
- Focused automated regression tests pass.
- The relevant behaviors have been physically tested and recorded.
- No previously working behavior has been silently lost.

**Step 1 does not make the robot infallible. It makes the current action system bounded, observable, controllable and honest — a reliable base for later learning and new hardware.**
