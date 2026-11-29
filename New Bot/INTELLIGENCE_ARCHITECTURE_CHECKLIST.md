# Robot Intelligence Architecture — Implementation Checklist

**Target branch:** `yoloe-perception`  
**Status:** Step 1 implementation complete and automated tests passing; user review is pending. Steps 2–5 remain blocked.  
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

- [x] **Step 1 — Create a general representation of the robot's body capabilities.** IMPLEMENTED; awaiting user review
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

## Initial body inventory (source-confirmed baseline; not an exhaustive future capability list)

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
- [x] Confirm through test execution and source review that motor dispatch, navigation behavior, and prompt routing are unchanged.

## Current verification record

- Source changes are limited to capability metadata, live read-only status reporting, runtime registration, and tests. Drive availability reads a cached connection property and does not issue a BLE STATUS request.
- The existing movement controller operations and navigation algorithms were not intentionally changed.
- No task-specific goal parser, new navigation shortcut, motor dispatch path, or 200 ms watchdog was added.
- GitHub Actions ran all Step 1 tests successfully: **32 tests passed in 0.013 seconds**.
- Successful run: https://github.com/Gusgus3232/Robot/actions/runs/46318541704
- The workflow is defined at `.github/workflows/step1-body-capabilities.yml` and runs the focused tests on branch updates.
- Run from the `New Bot` directory:
  - `python capabilities_test.py`
  - `python body_capability_integration_test.py`
  - `python voice_input_status_test.py`
  - Or run all three together: `python -m unittest capabilities_test body_capability_integration_test voice_input_status_test`

## Step 1 acceptance criteria

Step 1 implementation criteria are satisfied by the source review and passing automated tests:

1. [x] The active robot runtime can produce a deterministic body-capability catalog from its real registered interfaces.
2. [x] The catalog describes low-level sensing and actuation affordances, not task-specific behaviors.
3. [x] Each capability includes inputs, outputs, preconditions, constraints, possible effects, feedback, and evidence limitations.
4. [x] Availability is truthful and can distinguish available, unavailable, and unknown.
5. [x] The current robot is not falsely advertised as having arm/gripper manipulation or physical-motion feedback it does not possess.
6. [x] Capability metadata is validated and the automated test suite passes.
7. [x] Existing robot movement/perception execution paths are unchanged; the catalog uses metadata and read-only status checks only.
8. [x] No new regex/task-specific behavior handlers are introduced.
9. [x] No 200 ms watchdog is introduced.
10. [x] Physical behavior is not claimed to be verified by software-only tests.

**Exit rule:** Do not start Step 2 until the user has reviewed the Step 1 implementation and its tests, and explicitly agrees that Step 1 is accepted. Step 1 is implemented; acceptance remains pending user review.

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
