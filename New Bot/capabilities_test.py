import json
import unittest

from robot.core.capabilities import (
    CapabilityAvailability,
    CapabilityDescriptor,
    CapabilityFeedback,
    CapabilityInput,
    CapabilityOutput,
    CapabilityRegistry,
    SubsystemDescriptor,
)


def make_feedback():
    return CapabilityFeedback(
        name="command_result",
        description="Reports the controller response.",
        evidence_kind="command_acknowledgement",
        supports=("The controller accepted the request.",),
        limitations=("It does not prove physical movement.",),
    )


def make_descriptor(identifier="locomotion.test"):
    return CapabilityDescriptor(
        identifier=identifier,
        name="Test actuator",
        kind="actuator",
        interaction_mode="command",
        domain="locomotion",
        description="A generic test actuator.",
        inputs=(
            CapabilityInput(
                name="level",
                value_type="number",
                description="Normalized command level.",
                unit="normalized",
                minimum=-1.0,
                maximum=1.0,
            ),
        ),
        outputs=(
            CapabilityOutput("accepted", "boolean", "Whether the controller accepted the request."),
        ),
        preconditions=("The controller is connected.",),
        constraints=("The command is limited to the normalized range.",),
        possible_effects=("May change the physical state of the body.",),
        feedback=(make_feedback(),),
        implementation_ref="test.controller.command",
    )


class CapabilityModelTests(unittest.TestCase):
    def test_numeric_input_bounds_are_validated(self):
        with self.assertRaises(ValueError):
            CapabilityInput(
                name="level",
                value_type="number",
                description="Level.",
                minimum=2,
                maximum=1,
            )

    def test_input_default_is_validated_and_serialized(self):
        item = CapabilityInput(
            name="speed",
            value_type="number",
            description="Normalized speed.",
            minimum=0.0,
            maximum=1.0,
            default=0.4,
            has_default=True,
        )
        self.assertEqual(item.to_dict()["default"], 0.4)

    def test_input_default_outside_declared_range_is_rejected(self):
        with self.assertRaises(ValueError):
            CapabilityInput(
                name="speed",
                value_type="number",
                description="Normalized speed.",
                minimum=0.0,
                maximum=1.0,
                default=1.2,
                has_default=True,
            )

    def test_exclusive_minimum_is_preserved_in_catalog(self):
        item = CapabilityInput(
            name="duration",
            value_type="number",
            description="Positive duration.",
            minimum=0.0,
            exclusive_minimum=True,
        )
        self.assertTrue(item.to_dict()["exclusive_minimum"])

    def test_exclusive_minimum_requires_a_bound(self):
        with self.assertRaises(ValueError):
            CapabilityInput(
                name="duration",
                value_type="number",
                description="Duration.",
                exclusive_minimum=True,
            )

    def test_non_numeric_input_cannot_have_numeric_bounds(self):
        with self.assertRaises(ValueError):
            CapabilityInput(
                name="label",
                value_type="string",
                description="Label.",
                minimum=0,
            )

    def test_object_array_outputs_require_item_properties(self):
        with self.assertRaises(ValueError):
            CapabilityOutput(
                name="detections",
                value_type="array",
                description="Detected objects.",
                item_type="object",
            )

    def test_output_schema_preserves_optional_and_nullable(self):
        output = CapabilityOutput(
            name="track_id",
            value_type="integer",
            description="Optional tracker identity.",
            nullable=True,
            required=False,
        )
        self.assertFalse(output.to_dict()["required"])
        self.assertTrue(output.to_dict()["nullable"])

    def test_feedback_requires_evidence_limitations(self):
        with self.assertRaises(ValueError):
            CapabilityFeedback(
                name="result",
                description="A result.",
                evidence_kind="sensor_observation",
                supports=("An observation exists.",),
                limitations=(),
            )

    def test_descriptor_rejects_unknown_interaction_mode(self):
        descriptor = make_descriptor()
        with self.assertRaises(ValueError):
            CapabilityDescriptor(
                identifier="test.bad_mode",
                name=descriptor.name,
                kind=descriptor.kind,
                interaction_mode="unknown",
                domain=descriptor.domain,
                description=descriptor.description,
                inputs=descriptor.inputs,
                outputs=descriptor.outputs,
                preconditions=descriptor.preconditions,
                constraints=descriptor.constraints,
                possible_effects=descriptor.possible_effects,
                feedback=descriptor.feedback,
                implementation_ref=descriptor.implementation_ref,
            )

    def test_descriptor_rejects_duplicate_input_names(self):
        first = CapabilityInput("x", "number", "First input.")
        second = CapabilityInput("x", "number", "Second input.")
        with self.assertRaises(ValueError):
            CapabilityDescriptor(
                identifier="test.duplicate",
                name="Duplicate inputs",
                kind="actuator",
                interaction_mode="command",
                domain="test",
                description="Invalid descriptor.",
                inputs=(first, second),
                outputs=(
                    CapabilityOutput("accepted", "boolean", "Whether the request was accepted."),
                ),
                preconditions=("Ready.",),
                constraints=("Bounded.",),
                possible_effects=("May act.",),
                feedback=(make_feedback(),),
                implementation_ref="test.handler",
            )

    def test_unknown_state_requires_reason(self):
        with self.assertRaises(ValueError):
            CapabilityAvailability("unknown")

    def test_unavailable_state_requires_reason(self):
        with self.assertRaises(ValueError):
            CapabilityAvailability("unavailable")

    def test_registry_rejects_duplicate_capability_ids(self):
        registry = CapabilityRegistry()
        registry.register(
            make_descriptor(),
            availability=CapabilityAvailability("available"),
        )
        with self.assertRaises(ValueError):
            registry.register(
                make_descriptor(),
                availability=CapabilityAvailability("available"),
            )

    def test_snapshot_is_sorted_and_json_serializable(self):
        registry = CapabilityRegistry()
        registry.register(
            make_descriptor("vision.observe"),
            availability=CapabilityAvailability("available"),
        )
        registry.register(
            make_descriptor("locomotion.drive"),
            availability=CapabilityAvailability("unknown", "Not queried."),
        )

        snapshot = registry.snapshot()
        self.assertEqual(
            [item["id"] for item in snapshot["capabilities"]],
            ["locomotion.drive", "vision.observe"],
        )
        self.assertEqual(json.loads(registry.to_json()), snapshot)
        self.assertEqual(registry.to_json(), registry.to_json())

    def test_live_availability_is_rechecked_for_each_snapshot(self):
        registry = CapabilityRegistry()
        states = iter((
            CapabilityAvailability("available"),
            CapabilityAvailability("unavailable", "Drive disconnected."),
        ))
        registry.register(
            make_descriptor(),
            availability_provider=lambda: next(states),
        )

        first = registry.snapshot()["capabilities"][0]["availability"]
        second = registry.snapshot()["capabilities"][0]["availability"]
        self.assertEqual(first["state"], "available")
        self.assertEqual(second["state"], "unavailable")
        self.assertEqual(second["reason"], "Drive disconnected.")

    def test_provider_failure_becomes_unknown_not_available(self):
        def broken_provider():
            raise RuntimeError("status unavailable")

        registry = CapabilityRegistry()
        registry.register(
            make_descriptor(),
            availability_provider=broken_provider,
        )
        availability = registry.snapshot()["capabilities"][0]["availability"]
        self.assertEqual(availability["state"], "unknown")
        self.assertIn("status unavailable", availability["reason"])

    def test_unavailable_subsystem_is_separate_from_executable_capabilities(self):
        registry = CapabilityRegistry()
        registry.register_subsystem(
            SubsystemDescriptor(
                identifier="manipulation",
                name="Arm subsystem",
                domain="manipulation",
                description="No arm controller is integrated.",
            ),
            availability=CapabilityAvailability(
                "unavailable", "No arm controller is registered."
            ),
        )
        snapshot = registry.snapshot()
        self.assertEqual(snapshot["capabilities"], [])
        self.assertEqual(snapshot["subsystems"][0]["id"], "manipulation")
        self.assertEqual(
            snapshot["subsystems"][0]["availability"]["state"],
            "unavailable",
        )

    def test_registry_is_metadata_only(self):
        registry = CapabilityRegistry()
        registry.register(
            make_descriptor(),
            availability=CapabilityAvailability("available"),
        )
        self.assertFalse(hasattr(registry, "execute"))
        self.assertFalse(hasattr(registry, "dispatch"))


if __name__ == "__main__":
    unittest.main()
