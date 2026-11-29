# Robot Intelligence Architecture — Implementation Checklist

**Target branch:** `step1-hardware-truth` (branched from `yoloe-perception`)  
**Status:** Step 1 REOPENED. Hardware-truth integration and camera recovery are under correction; physical validation and legacy audit remain outstanding. Steps 2–5 are blocked.  
**Purpose:** Replace task-specific behavior selection with a general decision-and-action architecture grounded in the robot's actual body capabilities.

## Governing principles

- The robot is an embodied intelligence, not a collection of hardcoded task handlers.
- User goals describe desired outcomes. They must not be translated into task-specific code paths or regex-selected behaviors.
- The AI reasons about goals and the body model. It does not directly bypass controllers or issue raw hardware protocol commands.
- Body capabilities describe physical/sensory affordances and their real constraints, not user tasks.
- Existing controllers remain execution mechanisms. They are not the source of the robot's intelligence.
- Every action must have observable results and honest uncertainty. Command acceptance is not proof of physical success.
- Build in small, testable increments. No speculative large rewrite.
- Do not add or reinstate a 200 ms watchdog.
- Do not claim physical verification without evidence from the physical robot.

## Architecture work sequence

- [ ] **Step 1 — Create and enforce one truthful representation of the robot's body capabilities.** REOPENED; acceptance blocked
- [ ] Step 2 — Build the structured AI decision interface using that representation.
- [ ] Step 3 — Build the validated action executor that translates generic decisions into existing body-controller operations.
- [ ] Step 4 — Build the observation/evaluation feedback loop so the AI can compare expected and actual outcomes and adapt.
- [ ] Step 5 — Validate generalization with previously unprogrammed goals and compound tasks.

Only Step 1 may be implemented until its acceptance criteria are met. Do not begin Steps 2–5 opportunistically.

---

# Step 1 — General body-capability representation

## Objective

Create one authoritative, machine-readable description of what this particular robot can sense and physically do, independent of any particular user goal.

The representation must describe the robot's actual body and available interfaces. It must not encode tasks such as approaching a handbag, pushing a book, following a person, or picking up an object as built-in behaviors.

## Required capability model

Each capability must be representable with:

- [x] Stable capability identifier and human-readable name.
- [x] Capability kind/category (for example: sensing, locomotion, manipulation, communication, or state feedback).
- [x] Interaction mode distinguishing a command, a request/response query, and an asynchronous event stream.
- [x] What the capability does in physical/observable terms.
- [x] Inputs and their types, units, valid ranges, defaults, and required/optional status.
- [x] Preconditions and availability requirements.
- [x] Physical and operational constraints, including limits and whether an operation is continuous or bounded.
- [x] Expected effects, expressed as possible state changes rather than guaranteed outcomes.
- [x] Feedback/results the capability can provide, with typed output fields.
- [x] What the feedback proves and what it does not prove.
- [x] Whether the capability is currently available, unavailable, or in an unknown state, with a reason.
- [x] A link to the existing implementation/controller that can perform it, without exposing raw hardware details to the reasoning model unnecessarily.

## Representation rules

- [x] Separate *body primitives* from *composed behaviors*. A primitive describes an underlying sensor or actuator affordance. A composed behavior is a later plan made by combining primitives; it is not a body primitive.
- [x] Do not use natural-language goal verbs, regexes, or task names to define capability availability.
- [x] The model is built from active registered hardware/sensor interfaces and explicit capability metadata, not a hand-maintained list of user tasks.
- [x] A capability must not be marked available if its required hardware/controller is absent or unavailable; retain an explicit unavailable state and reason for transparency.
- [x] Unknown limits or feedback must be represented as unknown/unavailable, never guessed.
- [x] Preserve existing controller ownership and safety boundaries. This step must not create a second route to hardware.
- [x] Keep the representation serializable and deterministic so it can later be supplied to different reasoning models.
- [x] Capability metadata must not claim abilities the current robot does not have. In particular, arm manipulation is recorded as an unavailable subsystem, not an executable capability.
- [x] Perception is a sensing capability; a perception result is evidence, not a physical action.
- [x] A movement command's acknowledgement is not measured wheel motion. Camera-derived apparent size is not metric distance.

## Initial body inventory (only what the active runtime currently registers; unregistered hardware remains unknown)

| Subsystem | Current implementation evidence | Representation constraints |
|---|---|---|
| Camera / visual perception | `PerceptionRuntime`, YOLOE detections, ByteTrack tracking | Report frame/detection freshness and uncertainty; detections are not guaranteed ground truth. |
| Speech input | `IpWebcamVoiceInput`, external IP Webcam audio stream, FFmpeg, local Vosk | Describe this as external speech transcription, not general sound understanding; listener/stream/dependency availability must be truthful. |
| Differential mobile base | `MovementTools` → `MotionController` → `DriveInterface` / `BleMakeblockDrive` | Describe linear/angular command inputs and their units/ranges; feedback currently confirms commands/commanded outputs, not wheel odometry. |
| Motion state | `MotionController.get_status()`, drive status | Distinguish controller task state, BLE connection, firmware acknowledgement, commanded output, and unavailable physical-motion measurement. |
| Motion safety guard | `SafetyGuard` exists, but active `MovementTools` constructs `MotionController(drive)` without it | Record the active guard as unavailable; do not imply a safety-rated emergency stop or invent an interlock. |
| Object-directed navigation | `NavigationController` | Existing high-level composed behavior; do not treat it as a primitive body capability or make it the only way to move toward goals. |
| Arm / gripper manipulation | Not present in active `robot_chat.py` wiring | Must be marked unavailable/not implemented; do not expose push, grasp, lift, or manipulation capability. |

## Implementation tasks

- [x] Inspect and document the actual active runtime wiring and current sensor/actuator interfaces.
- [x] Define typed capability data structures with validation, typed inputs/outputs, units, bounds, defaults, optional/null semantics, and command/query/event-stream modes.
- [x] Define a registry/catalog for capability metadata, separate from the existing LLM function/tool registry.
- [x] Register current visual sensing capabilities from the active perception runtime.
- [x] Register the differential-drive body primitive from the active movement controller.
- [x] Represent motion-state feedback and its evidence limitations.
- [x] Represent speech input as external speech transcription, with live listener/stream/dependency availability.
- [x] Represent absent/unavailable subsystems explicitly without inventing capabilities (arm/gripper and the unattached active motion SafetyGuard are unavailable).
- [x] Add deterministic serialization of the body model.
- [x] Add validation that rejects incomplete, contradictory, or unsupported capability descriptions.
- [x] Add focused unit and integration test files for descriptors, serialization, live availability, metadata-only behavior, and active-interface registration.
- [x] Execute the new automated test files and resolve any failures.
- [ ] Confirm through test execution and source review that all legacy routing paths are reconciled; this audit is still in progress.

## Hardware-truth remediation — current branch

The previous Step 1 implementation did not enforce its own inventory. A fabricated answer claimed a 90-degree camera, four independently controlled motors, LIDAR, four ultrasonic sensors, a 6-axis IMU, speaker, and LEDs. Those claims were not grounded in the active runtime. This invalidated the earlier acceptance conclusion.

Changes made on `step1-hardware-truth`:

- [x] Removed `get_robot_status()` and its tool registration; it returned a fixed `connected: True`.
- [x] Removed startup log messages that declared the motor controller online without checking the live interface.
- [x] The conversation agent refreshes the live capability catalog in its system context on every turn.
- [x] The autonomous task planner receives the same live catalog and refreshes it before every planner decision.
- [x] Both reasoning paths distinguish composed software tools from physical hardware; a registered navigation tool does not imply a new sensor or actuator.
- [x] Added `get_body_inventory`, backed by the same `CapabilityRegistry` rather than a second manually maintained inventory.
- [x] Camera reads now use bounded FFmpeg open/read timeouts where supported, count failed reads, and trigger reconnect attempts with exponential backoff.
- [x] Camera `connected` now requires both an open transport and a fresh frame; transport state and frame freshness are reported separately.
- [x] Scene inventory and visual query already reject detector snapshots older than 1.5 seconds; this remains an explicit stale-observation failure.
- [x] Removed the old goal-specific regex navigation fast path and delayed planner-bypass navigation fallback from `AutonomousTaskRunner`. Generic planner decisions remain responsible for choosing registered actions.
- [x] Retired `New Bot/main.py`, the separate direct-drive runtime that bypassed the active `MotionController` ownership path.
- [x] Retired `New Bot/direct_motor_test.py`, which issued full-output movement commands outside the shared controller.
- [x] Retired `New Bot/agent_test.py`, whose simulated `get_robot_status` tool was another source of stale status semantics.
- [x] Retired `New Bot/tool_registry_test.py`, which registered another simulated `get_robot_status` tool.
- [x] Removed the tracked `New Bot/.venv` tree (967 files) and added a root `.gitignore` for local environments and generated Python artifacts.
- [x] Added hardware-truth and camera transport regression tests.

Still outstanding:

- [ ] Audit every remaining runtime entry point, planner prompt, tool registry and legacy script for duplicate or contradictory hardware descriptions. In particular, `ToolRouter` still contains deterministic parsing for explicit perception/motion and broad physical-goal handoff; these are not yet reconciled with the intended general decision architecture.
- [x] Remove the committed Python virtual environment from version control and prevent it from being re-added with `.gitignore`.
- [ ] Verify that the body inventory and executable tool registry cannot drift in a way that makes a tool imply unregistered hardware.
- [ ] Verify the actual drive connection transitions at runtime; a cached connection property is not a substitute for end-to-end physical testing.
- [ ] Physically interrupt and restore the camera stream; confirm recovery, fresh timestamps, stale detection rejection, and honest user-facing status.
- [ ] Test an ordinary hardware question against the running Ollama model and confirm it does not invent unregistered peripherals.
- [ ] Run the full test suite after the latest commit and inspect CI results.
- [ ] Review the diff before merging this branch.

No physical robot behavior has been verified by these code changes or software-only tests. No 200 ms watchdog was added.

## Current verification record

- Historical baseline: the earlier implementation passed 32 software tests, but those tests did not exercise the normal conversational hardware-question path. That result is not sufficient for Step 1 acceptance.
- Latest hardware-truth branch CI run: https://github.com/Gusgus3232/Robot/actions/runs/46321327739 — **37 tests passed** on commit `7d32ad27865c7e9043d5d1ec22919a506de1c7ee`.
- Two intermediate CI runs failed because a prompt-string edit introduced an unterminated Python string. The syntax error was corrected, and the latest run passed all 37 tests.
- Legacy entry point, unsafe direct motor test, simulated status examples, and tracked virtual environment have been retired from this branch.
- Added `New Bot/hardware_truth_test.py`; CI installs `bleak`, `numpy`, and `opencv-python-headless` and runs it with the existing Step 1 suites.
- Physical camera recovery, BLE transitions, and natural-language hardware grounding have not yet been tested on the user's robot.
- The capability registry remains metadata-only; it does not independently detect arbitrary attached hardware. Hardware must be explicitly registered from a real runtime interface, otherwise it remains unknown.
- No 200 ms watchdog has been added.
- Do not treat a passing CI run as proof of physical connectivity, camera recovery, or model compliance.

## Step 1 acceptance criteria

Step 1 is reopened. These criteria are not yet accepted:

1. [ ] One authoritative inventory is generated from the active runtime and is the sole source of hardware claims.
2. [ ] Ordinary hardware questions are grounded in that inventory, including when tool routing fails.
3. [ ] Hardware absent from the inventory is reported as unknown/not registered.
4. [ ] Disconnected or stale sensors are not described as available.
5. [ ] No fallback path or stale prompt can invent hardware capabilities.
6. [ ] Drive connection state reflects the live active interface.
7. [ ] Camera stream recovery is demonstrated; frame and detector freshness recover correctly after interruption.
8. [ ] Legacy registries, prompts, entry points and scripts have been audited and contradictory paths retired or reconciled.
9. [ ] Automated tests pass on the latest branch head.
10. [ ] Supervised physical tests confirm the software reports match observed hardware behavior.
11. [ ] Remaining deterministic router parsers have been reviewed and either justified as low-level command syntax or retired; they must not become task-specific goal handlers.

**Exit rule:** Do not start Step 2 until the hardware-truth path, legacy audit, automated tests and physical checks have been reviewed and the user explicitly accepts Step 1.

---

## Later steps — intentionally not started

### Step 2 — Structured AI decision interface

- [ ] Define a compact, model-independent decision contract.
- [ ] Include objective, current world understanding, selected generic action, expected result, verification evidence, and contingency.
- [ ] Use structured output rather than relying on a large native function/tool-call schema.
- [ ] Validate decisions against the Step 1 body-capability catalog.
- [ ] Test parsing, malformed output, unsupported actions, and model errors without moving hardware.

### Step 3 — Validated action executor

- [ ] Translate generic action decisions into existing controller operations.
- [ ] Preserve one authoritative motion controller and cancellation/ownership rules.
- [ ] Validate inputs, preconditions, limits, and availability before dispatch.
- [ ] Return structured accepted/running/completed/failed results with evidence provenance.
- [ ] Do not implement task-specific action handlers.

### Step 4 — Observation and evaluation loop

- [ ] Capture the predicted outcome before execution.
- [ ] Collect fresh observations and controller feedback after meaningful action boundaries.
- [ ] Compare actual evidence with predicted outcomes.
- [ ] Identify success, failure, uncertainty, and lack of progress.
- [ ] Allow the AI to revise its plan based on evidence.
- [ ] Keep low-level control loops local; do not ask the LLM to micromanage motor updates.

### Step 5 — Generalization and integration validation

- [ ] Test goals that have no corresponding hardcoded behavior.
- [ ] Test multi-step goals requiring capability composition.
- [ ] Test unexpected obstacles, missing objects, unavailable capabilities, and failed actions.
- [ ] Verify the AI adapts rather than repeating failed actions.
- [ ] Verify honest completion and failure reporting.
- [ ] Perform supervised physical tests only after software and safety checks pass.
