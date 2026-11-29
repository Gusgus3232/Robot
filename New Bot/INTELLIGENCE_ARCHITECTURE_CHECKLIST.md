# Robot Intelligence Architecture — Implementation Checklist

**Target branch:** `yoloe-perception`  
**Status:** Step 1 in progress; all later steps blocked until Step 1 is accepted.  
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

- [ ] **Step 1 — Create a general representation of the robot's body capabilities.** ACTIVE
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

- [ ] Stable capability identifier and human-readable name.
- [ ] Capability kind/category (for example: sensing, locomotion, manipulation, communication, or state feedback).
- [ ] What the capability does in physical/observable terms.
- [ ] Inputs and their types, units, valid ranges, defaults, and required/optional status.
- [ ] Preconditions and availability requirements.
- [ ] Physical and operational constraints, including limits and whether an operation is continuous or bounded.
- [ ] Expected effects, expressed as possible state changes rather than guaranteed outcomes.
- [ ] Feedback/results the capability can provide.
- [ ] What the feedback proves and what it does not prove.
- [ ] Whether the capability is currently available, unavailable, or in an unknown state, with a reason.
- [ ] A link to the existing implementation/controller that can perform it, without exposing raw hardware details to the reasoning model unnecessarily.

## Representation rules

- [ ] Separate *body primitives* from *composed behaviors*. A primitive describes an underlying sensor or actuator affordance. A composed behavior is a later plan made by combining primitives; it is not a body primitive.
- [ ] Do not use natural-language goal verbs, regexes, or task names to define capability availability.
- [ ] The model must be derived from registered hardware/sensor interfaces and explicit capability metadata, not a hand-maintained list of user tasks.
- [ ] A capability must not be advertised if its required hardware/controller is absent or unavailable.
- [ ] Unknown limits or feedback must be represented as unknown/unavailable, never guessed.
- [ ] Preserve existing controller ownership and safety boundaries. This step must not create a second route to hardware.
- [ ] Keep the representation serializable and deterministic so it can later be supplied to different reasoning models.
- [ ] Capability metadata must not claim abilities the current robot does not have. In particular, do not advertise arm manipulation until an arm controller and hardware are actually integrated.
- [ ] Perception is a sensing capability; a perception result is evidence, not a physical action.
- [ ] A movement command's acknowledgement is not measured wheel motion. Camera-derived apparent size is not metric distance.

## Initial body inventory (source-confirmed baseline; not an exhaustive future capability list)

| Subsystem | Current implementation evidence | Representation constraints |
|---|---|---|
| Camera / visual perception | `PerceptionRuntime`, YOLOE detections, ByteTrack tracking | Report frame/detection freshness and uncertainty; detections are not guaranteed ground truth. |
| Differential mobile base | `MovementTools` → `MotionController` → `DriveInterface` / `BleMakeblockDrive` | Describe linear/angular command inputs and their units/ranges; feedback currently confirms commands/commanded outputs, not wheel odometry. |
| Motion state | `MotionController.get_status()`, drive status | Distinguish controller task state, BLE connection, firmware acknowledgement, commanded output, and unavailable physical-motion measurement. |
| Object-directed navigation | `NavigationController` | Existing high-level composed behavior; do not treat it as a primitive body capability or make it the only way to move toward goals. |
| Arm / gripper manipulation | Not present in active `robot_chat.py` wiring | Must be marked unavailable/not implemented; do not expose push, grasp, lift, or manipulation capability. |

## Implementation tasks

- [ ] Inspect and document the actual active runtime wiring and all current sensor/actuator interfaces.
- [ ] Define typed capability data structures with validation.
- [ ] Define a registry/catalog for capability metadata, separate from the existing LLM function/tool registry.
- [ ] Register the current visual sensing capability from the active perception runtime.
- [ ] Register the differential-drive body primitive from the active movement controller.
- [ ] Represent motion-state feedback and its evidence limitations.
- [ ] Represent absent/unavailable subsystems explicitly without inventing capabilities.
- [ ] Add deterministic serialization of the body model.
- [ ] Add validation that rejects incomplete, contradictory, or unsupported capability descriptions.
- [ ] Add unit tests for valid/invalid descriptors, duplicate identifiers, unavailable hardware, constraints, feedback semantics, and stable serialization.
- [ ] Confirm this work does not change motor dispatch, navigation behavior, prompt routing, or physical robot behavior.

## Step 1 acceptance criteria

Step 1 is not complete until all are true:

1. The active robot runtime can produce a deterministic body-capability catalog from its real registered interfaces.
2. The catalog describes low-level sensing and actuation affordances, not task-specific behaviors.
3. Each capability includes inputs, preconditions, constraints, possible effects, feedback, and evidence limitations.
4. Availability is truthful and can distinguish available, unavailable, and unknown.
5. The current robot is not falsely advertised as having arm/gripper manipulation or physical-motion feedback it does not possess.
6. Capability metadata is validated and has comprehensive automated unit tests.
7. Existing robot movement/perception execution is unchanged by Step 1.
8. No new regex/task-specific behavior handlers are introduced.
9. No 200 ms watchdog is introduced.
10. Physical behavior is not claimed to be verified by software-only tests.

**Exit rule:** Do not start Step 2 until the user has reviewed the Step 1 implementation and its tests, and the acceptance criteria above are satisfied.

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
