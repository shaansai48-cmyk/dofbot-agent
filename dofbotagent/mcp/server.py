#!/usr/bin/env python3
"""
Model Context Protocol (MCP) Stdio Server for DofbotAgent (`dofbot-mcp`).
Enables zero-friction import into any MCP-compatible AI harness:
- Google Antigravity (`mcp_config.json` / `.agents/plugins/dofbot-agent/mcp_config.json`)
- Amazon Kiro (`.kiro/settings/mcp.json`)
- Claude Code (`.mcp.json`), Cursor (`.cursor/mcp.json`), VS Code, and custom harnesses.

Speaks strict newline-delimited JSON-RPC 2.0 over stdin/stdout (all diagnostic logs go to stderr).
"""
import argparse
import json
import os
import sys
from typing import Any

from dofbotagent import __version__
from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.application.command_router import DofbotCommandRouter
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.visual_engine import VisualTargetObservation

PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "dofbot_status",
        "description": "Return DOFBOT connection state, live 6-DOF pose, GPU vision backend, camera stream status, and enrolled face identities.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "dofbot_command",
        "description": "Execute any DofbotAgent slash command (e.g. '/wave', '/home', '/scenario face_follow on') or natural-language instruction through the L2 Planner -> L3 Safety Guardian -> L4 Executor pipeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Slash command or plain-English robotics instruction"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_move_joints",
        "description": "Move all 6 DOFBOT serial bus servos safely through the L3 Safety Guardian (S1..S4, S6 in 0..180; S5 wrist roll in 0..270).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "angles": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0, "maximum": 270},
                    "minItems": 6,
                    "maxItems": 6,
                    "description": "6 target joint angles [s1, s2, s3, s4, s5, s6]",
                },
                "duration_ms": {
                    "type": "integer",
                    "minimum": 120,
                    "maximum": 5000,
                    "default": 800,
                    "description": "Interpolation duration in milliseconds",
                },
            },
            "required": ["angles"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_move_servo",
        "description": "Move a single DOFBOT servo (1=base pan, 2=shoulder, 3=elbow, 4=wrist pitch, 5=wrist roll, 6=gripper) with safety clamping.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "servo_id": {"type": "integer", "minimum": 1, "maximum": 6},
                "angle": {"type": "integer", "minimum": 0, "maximum": 270},
            },
            "required": ["servo_id", "angle"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_pose",
        "description": "Move the DOFBOT to a preset named pose or perform a built-in gesture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": [
                        "home", "center", "look_front", "look_up", "look_down",
                        "track_ready", "dog_sit", "dog_sniff_down", "dog_paw", "rest",
                        "wave", "nod", "shake", "inspect", "hold", "drop",
                        "grip_open", "grip_close",
                    ],
                    "description": "Preset pose, dog posture, or interactive gesture name",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_rgb",
        "description": "Set the DOFBOT expansion board RGB status LED color.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "color": {"type": "string", "enum": ["off", "red", "green", "blue", "yellow"]},
            },
            "required": ["color"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_estop",
        "description": "Immediately engage E-STOP: stop tracking and disable hardware servo torque on the DOFBOT.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "dofbot_torque_on",
        "description": "Clear E-STOP lockout and re-enable hardware servo torque on the DOFBOT.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "dofbot_see",
        "description": "Grab a live frame from the DOFBOT camera and run local GPU YOLO11-pose human/skeleton detection + YuNet/SFace facial recognition.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "dofbot_describe_scene",
        "description": "Capture a live frame from the DOFBOT camera and query the local Ollama Vision-Language Model (e.g. qwen3.5:4b) to describe the scene or answer a visual question.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "default": "Briefly describe what the robot camera sees: any people, where they are, and key objects.",
                    "description": "Visual question to ask about the current robot camera frame",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_face_manage",
        "description": "Manage local facial recognition enrollment and smooth dynamic tracking / find-human / find-object behaviors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "enroll", "forget", "track", "find_human", "find_object", "stop"],
                    "description": "Face/object tracking operation to perform",
                },
                "name": {
                    "type": "string",
                    "description": "Person or object name (required for enroll/forget/find_object; optional target filter for track/find_human)",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_dog_mode",
        "description": "Control Sitting Dog Mode: makes Dofbot sit upright like a curious dog looking up & deeply down around humans and things, shaking hands, inspecting objects/hands, and holding given objects.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "stop", "status", "shake", "inspect", "hold", "drop"],
                    "description": "Control Sitting Dog Mode or trigger paw handshake / inspect / hold / drop",
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_speak",
        "description": "Make Dofbot speak aloud via the host TTS speaker (non-blocking by default).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Spoken message for Dofbot to say aloud"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dofbot_calculate_visual_motion",
        "description": "Dynamic Visual Calculation API: dynamically compute smooth 6-DOF joint targets, FOV angular error, distance-adaptive gain, hysteresis lock state, and move duration from image recognition bounding-box data.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["face", "human", "object", "motion"], "default": "face"},
                "label": {"type": "string", "default": "target"},
                "cx": {"type": "number", "description": "Detected target center X in pixels"},
                "cy": {"type": "number", "description": "Detected target center Y in pixels"},
                "w": {"type": "number", "default": 80, "description": "Bounding box width in pixels"},
                "h": {"type": "number", "default": 80, "description": "Bounding box height in pixels"},
                "confidence": {"type": "number", "default": 0.9, "minimum": 0, "maximum": 1},
                "frame_width": {"type": "integer", "default": 640},
                "frame_height": {"type": "integer", "default": 480},
                "from_search": {"type": "boolean", "default": False},
                "apply": {"type": "boolean", "default": False, "description": "If true, also execute the calculated safe move on the DOFBOT"},
            },
            "required": ["cx", "cy"],
            "additionalProperties": False,
        },
    },
]


class DofbotMCPServer:
    """Standards-compliant JSON-RPC 2.0 MCP server wrapping DofbotMultiAgentOrchestrator."""

    def __init__(self, config: DofbotConfig | None = None):
        os.environ.setdefault("DOFBOT_QUIET_TRACE", "1")
        self.config = config or DofbotConfig.from_env()
        self.orchestrator = DofbotMultiAgentOrchestrator(config=self.config)
        self.router = DofbotCommandRouter(self.orchestrator)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no `id` and expect no response
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "dofbot-agent", "version": __version__},
                },
            )

        if method == "ping":
            return self._ok(req_id, {})

        if method == "tools/list":
            return self._ok(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                text, is_error = self._dispatch_tool(name, args)
                return self._ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": text}],
                        "isError": is_error,
                    },
                )
            except Exception as e:
                return self._ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Tool error ({name}): {e}"}],
                        "isError": True,
                    },
                )

        return self._err(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        if name == "dofbot_status":
            return json.dumps(self.orchestrator.health_status(), indent=2), False

        if name == "dofbot_command":
            text = str(args.get("text", "")).strip()
            if not text:
                return "Missing required parameter: text", True
            out = self.router.execute_text(text)
            return out, out.startswith(("❌", "🛑"))

        if name == "dofbot_move_joints":
            angles = args.get("angles")
            if not isinstance(angles, list) or len(angles) != 6:
                return "Parameter 'angles' must be a list of 6 integers.", True
            ms = int(args.get("duration_ms", 800))
            cmd = f"/move {' '.join(str(int(a)) for a in angles)} {ms}"
            out = self.router.execute_text(cmd)
            return out, out.startswith(("❌", "🛑"))

        if name == "dofbot_move_servo":
            sid = int(args["servo_id"])
            ang = int(args["angle"])
            out = self.router.execute_text(f"/servo {sid} {ang}")
            return out, out.startswith(("❌", "🛑"))

        if name == "dofbot_pose":
            pose_name = str(args["name"]).strip().lower()
            cmd_map = {
                "grip_open": "/grip open",
                "grip_close": "/grip close",
            }
            cmd = cmd_map.get(pose_name, f"/{pose_name}")
            out = self.router.execute_text(cmd)
            return out, out.startswith(("❌", "🛑"))

        if name == "dofbot_rgb":
            color = str(args["color"]).strip().lower()
            out = self.router.execute_text(f"/rgb {color}")
            return out, out.startswith(("❌", "🛑"))

        if name == "dofbot_estop":
            out = self.router.execute_text("/estop")
            return out, out.startswith("❌")

        if name == "dofbot_torque_on":
            out = self.router.execute_text("/torque on")
            return out, out.startswith("❌")

        if name == "dofbot_see":
            out = self.router.execute_text("/see")
            return out, out.startswith("❌")

        if name == "dofbot_describe_scene":
            q = str(
                args.get(
                    "question",
                    "Briefly describe what the robot camera sees: any people, where they are, and key objects.",
                )
            )
            out = self.orchestrator.describe_live_scene(question=q)
            return out, out.startswith("❌")

        if name == "dofbot_face_manage":
            act = str(args.get("action", "")).lower()
            person = str(args.get("name", "")).strip()
            if act == "list":
                return self.router.execute_text("/faces"), False
            if act == "enroll":
                if not person:
                    return "Parameter 'name' is required for action='enroll'.", True
                out = self.router.execute_text(f"/enroll {person}")
                return out, out.startswith("❌")
            if act == "forget":
                if not person:
                    return "Parameter 'name' is required for action='forget'.", True
                return self.router.execute_text(f"/forget {person}"), False
            if act == "track":
                cmd = f"/track {person}" if person else "/track"
                return self.router.execute_text(cmd), False
            if act == "find_human":
                cmd = f"/find {person}" if person else "/find"
                return self.router.execute_text(cmd), False
            if act == "find_object":
                if not person:
                    return "Parameter 'name' (object label e.g. 'cup') is required for action='find_object'.", True
                return self.router.execute_text(f"/find {person}"), False
            if act == "stop":
                return self.router.execute_text("/track stop"), False
            return f"Unknown face_manage action: {act}", True

        if name == "dofbot_dog_mode":
            act = str(args.get("action", "")).lower()
            if act == "start":
                return self.router.execute_text("/dog"), False
            if act == "stop":
                return self.router.execute_text("/dog stop"), False
            if act == "status":
                return json.dumps(self.orchestrator.dog_behavior.status_summary(), indent=2), False
            if act in ("shake", "inspect", "hold", "drop"):
                out = self.router.execute_text(f"/{act}")
                return out, out.startswith(("❌", "🛑"))
            return f"Unknown dog_mode action: {act}", True

        if name == "dofbot_speak":
            phrase = str(args.get("text", "")).strip()
            if not phrase:
                return "Missing required parameter: text", True
            return self.router.execute_text(f"/say {phrase}"), False

        if name == "dofbot_calculate_visual_motion":
            obs = VisualTargetObservation(
                kind=str(args.get("kind", "face")),  # type: ignore[arg-type]
                label=str(args.get("label", "target")),
                cx=float(args["cx"]),
                cy=float(args["cy"]),
                w=float(args.get("w", 80.0)),
                h=float(args.get("h", 80.0)),
                confidence=float(args.get("confidence", 0.9)),
                frame_width=int(args.get("frame_width", 640)),
                frame_height=int(args.get("frame_height", 480)),
            )
            apply_move = bool(args.get("apply", False))
            calc = self.orchestrator.calculate_visual_motion(
                obs,
                from_search=bool(args.get("from_search", False)),
                bypass_settle=not apply_move,
                commit_state=apply_move,
            )
            payload = calc.model_dump()
            if apply_move and calc.should_move:
                j = calc.recommended_joints
                out = self.router.execute_text(
                    f"/move {j[0]} {j[1]} {j[2]} {j[3]} {j[4]} {j[5]} {calc.recommended_duration_ms}"
                )
                payload["execution_message"] = out
                return json.dumps(payload, indent=2), out.startswith(("❌", "🛑"))
            return json.dumps(payload, indent=2), False

        return f"Unknown tool: {name}", True

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(self) -> None:
        """Read newline-delimited JSON-RPC messages from stdin and write responses to stdout."""
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as e:
                    resp = self._err(None, -32700, f"Parse error: {e}")
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
                    continue

                resp = self.handle_request(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    sys.stdout.flush()
        finally:
            self.orchestrator.shutdown()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MCP Stdio Server for Yahboom DOFBOT Multi-Agent Stack")
    p.add_argument("--host", default=None, help="DOFBOT IP address (default: DOFBOT_HOST or 192.168.50.76)")
    p.add_argument("--dry-run", action="store_true", help="Run against built-in 6-DOF simulator")
    p.add_argument("--no-llm", action="store_true", help="Disable internal LLM planner (let host harness plan)")
    return p


def main(argv: list[str] | None = None) -> int:
    # Keep stdout clean for JSON-RPC frames
    os.environ["DOFBOT_QUIET_TRACE"] = "1"
    args = build_parser().parse_args(argv)
    cfg = DofbotConfig.from_env()
    if args.host:
        cfg.host = args.host
    if args.dry_run:
        cfg.dry_run = True
    if args.no_llm:
        cfg.enable_llm_planner = False

    server = DofbotMCPServer(config=cfg)
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    sys.exit(main())
