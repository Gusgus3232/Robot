import json
import unittest
from unittest.mock import patch

from intelligence.agent import RobotAgent
from intelligence.autonomy import AutonomousTaskRunner
from intelligence.providers.ollama import OllamaProvider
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
        self.assertIn("AUTHORITATIVE LIVE BODY INVENTORY (JSON)", prompt)
        self.assertIn('"capabilities": []', prompt)
        self.assertIn("Unlisted hardware is unknown/not registered", prompt)
        self.assertNotIn("The robot has physical motors and a live camera", prompt)

    def test_autonomous_planner_receives_live_body_inventory(self):
        capabilities = CapabilityRegistry()
        runner = AutonomousTaskRunner(
            object(), ToolRegistry(), object(), body_capabilities=capabilities
        )
        prompt = runner._planner_system_prompt("planner base prompt")
        self.assertIn("LIVE BODY INVENTORY (compact; authoritative)", prompt)
        self.assertIn("Unlisted hardware is unknown/not registered", prompt)
        self.assertIn("motor count/layout", prompt)

    def test_router_no_tool_decision_does_not_remove_inventory_context(self):
        class Provider:
            def __init__(self):
                self.messages = None

            def chat(self, messages, tools=None):
                self.messages = messages
                return {"content": "Unregistered hardware is unknown.", "tool_calls": []}

        provider = Provider()
        agent = RobotAgent(provider, ToolRegistry(), body_capabilities=CapabilityRegistry())
        agent.router.route = lambda *args, **kwargs: []
        answer = agent.run("What hardware do you have?")
        self.assertIn("unknown", answer.lower())
        self.assertIsNotNone(provider.messages)
        self.assertIn(
            "AUTHORITATIVE LIVE BODY INVENTORY",
            provider.messages[0]["content"],
        )
        self.assertIn(
            "Unlisted hardware is unknown/not registered",
            provider.messages[0]["content"],
        )

    def test_planner_inventory_omits_repeated_capability_schemas(self):
        class Inventory:
            def snapshot(self):
                return {
                    "schema_version": 1,
                    "subsystems": [{
                        "name": "Drive base",
                        "domain": "locomotion",
                        "description": "Detailed subsystem description",
                        "availability": {"state": "available"},
                    }],
                    "capabilities": [{
                        "name": "Differential drive",
                        "kind": "actuator",
                        "domain": "locomotion",
                        "description": "Long description",
                        "inputs": [{"name": "linear", "description": "Detailed input"}],
                        "outputs": [{"name": "accepted", "description": "Detailed output"}],
                        "preconditions": ["Detailed precondition"],
                        "constraints": ["Detailed constraint"],
                        "possible_effects": ["Detailed effect"],
                        "feedback": [{"name": "ack", "description": "Detailed feedback"}],
                        "implementation_ref": "drive.controller",
                        "availability": {"state": "available"},
                    }],
                }

        runner = AutonomousTaskRunner(
            object(), ToolRegistry(), object(), body_capabilities=Inventory()
        )
        prompt = runner._planner_system_prompt("base")
        self.assertIn('"name":"Differential drive"', prompt)
        self.assertIn('"state":"available"', prompt)
        self.assertNotIn('"inputs"', prompt)
        self.assertNotIn('"implementation_ref"', prompt)
        self.assertNotIn("Detailed input", prompt)

    def test_planner_uses_constrained_json_and_bounded_ollama_generation(self):
        provider = OllamaProvider()
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"message":{"content":"{\\"status\\":\\"act\\",'
            b'\\"tool\\":\\"drive_toward_target\\",'
            b'\\"arguments\\":{\\"target\\":\\"shoe\\"},'
            b'\\"message\\":\\"Approaching the shoe\\"}",'
            b'"tool_calls":[]}}'
        )
        schemas = [{
            "type": "function",
            "function": {
                "name": "drive_toward_target",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        }]
        with patch("urllib.request.urlopen", return_value=response) as urlopen:
            result = provider.chat_planner(
                [{"role": "user", "content": "choose"}], tools=schemas
            )
        payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["options"]["num_predict"], 256)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 90)
        self.assertNotIn("tools", payload)
        self.assertIn("drive_toward_target", payload["format"]["properties"]["tool"]["enum"])
        self.assertEqual(
            result["tool_calls"][0]["function"]["arguments"],
            {"target": "shoe"},
        )

        with patch("urllib.request.urlopen", return_value=response) as urlopen:
            provider.chat([{"role": "user", "content": "chat"}])
        payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertNotIn("num_predict", payload["options"])
        self.assertNotIn("format", payload)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 300)

    def test_autonomous_planner_exposes_only_core_observe_act_tools(self):
        runner = AutonomousTaskRunner(object(), ToolRegistry(), object())
        self.assertEqual(
            runner.PLANNER_TOOLS,
            {
                "describe_scene",
                "inspect_visual_input",
                "move_robot",
                "stop_robot",
                "drive_toward_target",
            },
        )
        self.assertEqual(runner.MAX_TOOL_CALLS_PER_DECISION, 1)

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
