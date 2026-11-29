import unittest

from perception.tools import register_perception_tools
from intelligence.agent import RobotAgent
from robot.core.capabilities import (
    CapabilityAvailability,
    CapabilityRegistry,
    SubsystemDescriptor,
)
from robot.hardware.drive import SimulatedDrive
from robot.tools.movement import MovementTools
from robot.tools.registry import ToolRegistry


class FakePerceptionRuntime:
    def __init__(self, connected=True, running=True, frame_age=0.02, detection_age=0.04, ready=True):
        self.connected = connected
        self.running = running
        self.frame_age = frame_age
        self.detection_age = detection_age
        self.ready = ready

    def get_status(self):
        return {
            "connected": self.connected,
            "running": self.running,
            "has_frame": self.frame_age is not None,
            "frame_age_seconds": self.frame_age,
            "fast_model_ready": self.ready,
            "fast_detection_age_seconds": self.detection_age,
            "fast_model_error": None if self.ready else "model unavailable",
        }

    def describe_scene(self):
        return {"objects": []}

    def inspect_visual_input(self, instruction=None, target=None):
        return {"objects": []}


class ActiveBodyCapabilityIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.capabilities = CapabilityRegistry()
        self.runtime = FakePerceptionRuntime()
        self.drive = SimulatedDrive()
        self.movement = None
        register_perception_tools(
            self.tools, self.runtime, capability_registry=self.capabilities
        )
        self.movement = MovementTools(
            self.tools, self.drive, capability_registry=self.capabilities
        )
        self.capabilities.register_subsystem(
            SubsystemDescriptor(
                identifier="manipulation",
                name="Arm and end-effector subsystem",
                domain="manipulation",
                description="No arm controller is integrated.",
            ),
            availability=CapabilityAvailability(
                "unavailable", "No arm controller is registered."
            ),
        )
        self.capabilities.register_subsystem(
            SubsystemDescriptor(
                identifier="motion_safety_guard",
                name="Central motion safety guard",
                domain="safety",
                description="No SafetyGuard is attached to the active motion controller.",
            ),
            availability=CapabilityAvailability(
                "unavailable", "The active MotionController has no SafetyGuard attached."
            ),
        )

    def tearDown(self):
        if self.movement is not None:
            self.movement.shutdown()

    def _by_id(self):
        return {
            item["id"]: item
            for item in self.capabilities.snapshot()["capabilities"]
        }

    def test_catalog_contains_only_registered_body_and_sensor_primitives(self):
        catalog = self._by_id()
        self.assertEqual(
            set(catalog),
            {
                "locomotion.differential_drive",
                "locomotion.stop_base",
                "state_feedback.motion_controller",
                "state_feedback.camera_runtime",
                "vision.inventory_scene",
                "vision.query_objects",
            },
        )
        self.assertEqual(
            catalog["locomotion.differential_drive"]["interaction_mode"],
            "command",
        )
        self.assertEqual(
            catalog["vision.query_objects"]["interaction_mode"],
            "query",
        )
        self.assertEqual(
            catalog["state_feedback.camera_runtime"]["interaction_mode"],
            "query",
        )
        camera_outputs = {
            item["name"]: item
            for item in catalog["state_feedback.camera_runtime"]["outputs"]
        }
        self.assertIn("frame_age_seconds", camera_outputs)
        self.assertTrue(camera_outputs["frame_age_seconds"]["nullable"])
        self.assertNotIn("drive_toward_target", catalog)
        self.assertNotIn("manipulation.end_effector", catalog)
        subsystems = self.capabilities.snapshot()["subsystems"]
        manipulation = next(item for item in subsystems if item["id"] == "manipulation")
        self.assertEqual(manipulation["availability"]["state"], "unavailable")
        safety = next(item for item in subsystems if item["id"] == "motion_safety_guard")
        self.assertEqual(safety["availability"]["state"], "unavailable")

    def test_agent_exposes_current_body_catalog_without_tool_dispatch(self):
        agent = RobotAgent(
            provider=object(),
            tool_registry=self.tools,
            body_capabilities=self.capabilities,
        )
        catalog = agent.get_body_capability_catalog()
        self.assertIn("locomotion.differential_drive", {
            item["id"] for item in catalog["capabilities"]
        })
        self.assertEqual(self.drive.linear, 0.0)
        self.assertEqual(self.drive.angular, 0.0)

    def test_live_availability_comes_from_active_interfaces(self):
        catalog = self._by_id()
        self.assertEqual(
            catalog["locomotion.differential_drive"]["availability"]["state"],
            "available",
        )
        self.assertEqual(
            catalog["vision.query_objects"]["availability"]["state"],
            "available",
        )

    def test_disconnected_drive_marks_locomotion_unavailable(self):
        self.drive._connected = False
        catalog = self._by_id()
        self.assertEqual(
            catalog["locomotion.differential_drive"]["availability"]["state"],
            "unavailable",
        )

    def test_catalog_availability_does_not_issue_drive_status_io(self):
        async def forbidden_status():
            raise AssertionError("Capability availability must not query firmware status.")

        self.drive.get_status = forbidden_status
        catalog = self._by_id()
        self.assertEqual(
            catalog["locomotion.differential_drive"]["availability"]["state"],
            "available",
        )

    def test_unknown_drive_connection_state_is_not_marked_available(self):
        self.drive._connected = None
        catalog = self._by_id()
        self.assertEqual(
            catalog["locomotion.differential_drive"]["availability"]["state"],
            "unknown",
        )
        self.assertIn(
            "cannot report connection state",
            catalog["locomotion.differential_drive"]["availability"]["reason"],
        )

    def test_disconnected_camera_marks_visual_sensing_unavailable(self):
        self.runtime.connected = False
        catalog = self._by_id()
        self.assertEqual(
            catalog["vision.query_objects"]["availability"]["state"],
            "unavailable",
        )
        self.assertIn(
            "disconnected",
            catalog["vision.query_objects"]["availability"]["reason"],
        )

    def test_stale_camera_marks_visual_sensing_unavailable(self):
        self.runtime.frame_age = 2.0
        catalog = self._by_id()
        self.assertEqual(
            catalog["vision.query_objects"]["availability"]["state"],
            "unavailable",
        )
        self.assertIn(
            "stale",
            catalog["vision.query_objects"]["availability"]["reason"],
        )

    def test_catalog_generation_does_not_dispatch_motion(self):
        self.capabilities.snapshot()
        self.capabilities.to_json()
        self.assertEqual(self.drive.linear, 0.0)
        self.assertEqual(self.drive.angular, 0.0)

    def test_motion_feedback_explicitly_disclaims_wheel_measurement(self):
        feedback = self._by_id()[
            "locomotion.differential_drive"
        ]["feedback"]
        limitations = [
            limitation
            for item in feedback
            for limitation in item["limitations"]
        ]
        self.assertTrue(
            any("wheel rotation" in item for item in limitations)
        )


if __name__ == "__main__":
    unittest.main()
