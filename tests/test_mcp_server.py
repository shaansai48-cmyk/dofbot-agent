"""
End-to-end Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server tests (`dofbot-mcp`).
Validates compatibility with Antigravity, Kiro, Claude Code, Cursor, and generic MCP clients.
"""
import json
import os
import subprocess
import sys
import unittest

os.environ["DOFBOT_DISABLE_TRACE_FILE"] = "1"
os.environ["DOFBOT_QUIET_TRACE"] = "1"

from dofbotagent.config import DofbotConfig
from dofbotagent.mcp.server import TOOL_DEFINITIONS, DofbotMCPServer


class TestMCPServerProtocol(unittest.TestCase):
    def setUp(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        self.server = DofbotMCPServer(config=cfg)

    def tearDown(self):
        self.server.orchestrator.shutdown()

    def test_initialize_and_tools_list(self):
        init_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "dofbot-agent")
        self.assertIn("tools", init_resp["result"]["capabilities"])

        # Notifications must return None
        notif = self.server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(notif)

        list_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = list_resp["result"]["tools"]
        self.assertEqual(len(tools), len(TOOL_DEFINITIONS))
        tool_names = {t["name"] for t in tools}
        self.assertTrue({"dofbot_status", "dofbot_move_joints", "dofbot_estop", "dofbot_see", "dofbot_describe_scene"}.issubset(tool_names))

    def test_tool_calls_respect_safety_and_estop(self):
        # Status
        st = self.server.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "dofbot_status", "arguments": {}}}
        )
        self.assertFalse(st["result"]["isError"])
        payload = json.loads(st["result"]["content"][0]["text"])
        self.assertIn("pose", payload)

        # Clamped joint move
        mv = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "dofbot_move_joints", "arguments": {"angles": [220, 120, 40, 50, 90, 30], "duration_ms": 120}},
            }
        )
        self.assertFalse(mv["result"]["isError"])
        self.assertIn("Clamped", mv["result"]["content"][0]["text"])

        # E-STOP locks out subsequent motion
        self.server.handle_request(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "dofbot_estop", "arguments": {}}}
        )
        vetoed = self.server.handle_request(
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "dofbot_move_servo", "arguments": {"servo_id": 1, "angle": 90}}}
        )
        self.assertTrue(vetoed["result"]["isError"])
        self.assertIn("VETOED", vetoed["result"]["content"][0]["text"])

        # Torque restore unlocks motion
        self.server.handle_request(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "dofbot_torque_on", "arguments": {}}}
        )
        ok_pose = self.server.handle_request(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "dofbot_pose", "arguments": {"name": "look_up"}}}
        )
        self.assertFalse(ok_pose["result"]["isError"])

    def test_dynamic_visual_motion_api_and_dog_mode_mcp_tools(self):
        # Dynamic Visual Calculation API tool (stateless preview + apply=True execution)
        calc_resp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "dofbot_calculate_visual_motion",
                    "arguments": {
                        "kind": "object",
                        "label": "cup",
                        "cx": 140,
                        "cy": 180,
                        "w": 70,
                        "h": 90,
                        "from_search": True,
                        "apply": True,
                    },
                },
            }
        )
        self.assertFalse(calc_resp["result"]["isError"])
        calc_data = json.loads(calc_resp["result"]["content"][0]["text"])
        self.assertTrue(calc_data["should_move"])
        self.assertEqual(calc_data["target_label"], "cup")
        self.assertGreater(calc_data["recommended_joints"][0], 90)
        self.assertIn("execution_message", calc_data)

        # Sitting Dog Mode MCP tool (start -> status -> stop)
        dog_start = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "dofbot_dog_mode", "arguments": {"action": "start"}},
            }
        )
        self.assertFalse(dog_start["result"]["isError"])
        self.assertIn("Dog Mode STARTED", dog_start["result"]["content"][0]["text"])

        dog_status = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {"name": "dofbot_dog_mode", "arguments": {"action": "status"}},
            }
        )
        st_payload = json.loads(dog_status["result"]["content"][0]["text"])
        self.assertTrue(st_payload["active"])

        dog_stop = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {"name": "dofbot_dog_mode", "arguments": {"action": "stop"}},
            }
        )
        self.assertFalse(dog_stop["result"]["isError"])
        self.assertIn("stopped", dog_stop["result"]["content"][0]["text"])

        # Shake hands, hold, drop, and speak MCP tools
        for idx, act in enumerate(("shake", "inspect", "hold", "drop"), start=24):
            r = self.server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": "dofbot_dog_mode", "arguments": {"action": act}},
                }
            )
            self.assertFalse(r["result"]["isError"], f"dog_mode action={act} failed: {r}")

        self.server.orchestrator.speaker.backend = "none"
        sp = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {"name": "dofbot_speak", "arguments": {"text": "Hi, I am Dofbot!"}},
            }
        )
        self.assertFalse(sp["result"]["isError"])

    def test_stdio_subprocess_roundtrip(self):
        """Spawn the actual MCP stdio server subprocess and verify clean JSON-RPC over stdout."""
        env = dict(os.environ)
        env["DOFBOT_USE_GPU"] = "false"
        env["DOFBOT_DISABLE_TRACE_FILE"] = "1"
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "dofbot_rgb", "arguments": {"color": "green"}}},
        ]
        stdin_data = "\n".join(json.dumps(m) for m in messages) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "dofbotagent.mcp.server", "--dry-run", "--no-llm"],
            input=stdin_data,
            text=True,
            capture_output=True,
            env=env,
            timeout=20,
            check=True,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 3, f"Expected 3 clean JSON-RPC lines, got: {proc.stdout!r}")
        resps = [json.loads(line) for line in lines]
        self.assertEqual([r["id"] for r in resps], [1, 2, 3])
        self.assertIn("green", resps[2]["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
