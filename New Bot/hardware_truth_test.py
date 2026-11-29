import unittest
from unittest.mock import patch

from intelligence.agent import RobotAgent
from perception.camera import Camera
from robot.core.capabilities import CapabilityRegistry
from robot.tools.registry import ToolRegistry


class FakeCapture:
    def __init__(self, opened=True, reads=None):
        self.opened = opened
        self.reads = list(reads or [])
        self.released = False
        self.open_args = None

    def open(self, *args):
        self.open_args = args
        return self.opened

    def isOpened(self):
        return self.opened and not self.released

    def read(self):
        if self.reads:
            return self.reads.pop(0)
        return False, None

    def release(self):
        self.released = True


class HardwareTruthTests(unittest.TestCase):
    def test_agent_refreshes_system_context_from_live_registry(self):
        capabilities = CapabilityRegistry()
        agent = RobotAgent(object(), ToolRegistry(), body_capabilities=capabilities)
        agent._refresh_body_inventory_context()
        prompt = agent.messages[0]["content"]
        self.assertIn("AUTHORITATIVE LIVE BODY INVENTORY", prompt)
        self.assertIn('"capabilities": []', prompt)
        self.assertIn("Unlisted hardware is unknown/not registered", prompt)
        self.assertNotIn("The robot has physical motors and a live camera", prompt)

    def test_camera_read_failure_is_explicit_and_counted(self):
        capture = FakeCapture(reads=[(False, None)])
        with patch("perception.camera.cv2.VideoCapture", return_value=capture):
            camera = Camera("rtsp://camera.invalid/stream")
            camera.connect()
            self.assertIsNone(camera.read())
            self.assertEqual(camera.consecutive_read_failures, 1)
            self.assertIn("no frame", camera.last_error.lower())
            camera.disconnect()
            self.assertFalse(camera.is_connected())
            self.assertTrue(capture.released)

    def test_camera_success_updates_monotonic_frame_timestamp(self):
        import numpy as np

        capture = FakeCapture(reads=[(True, np.zeros((4, 4, 3), dtype=np.uint8))])
        with patch("perception.camera.cv2.VideoCapture", return_value=capture):
            camera = Camera("rtsp://camera.invalid/stream")
            camera.connect()
            observation = camera.read()
            self.assertIsNotNone(observation)
            self.assertGreater(observation.timestamp, 0)
            self.assertEqual(camera.consecutive_read_failures, 0)
            self.assertIsNone(camera.last_error)
            camera.disconnect()


if __name__ == "__main__":
    unittest.main()
