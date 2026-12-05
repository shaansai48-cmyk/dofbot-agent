"""
Command Router for DofbotAgent: handles slash commands, status/vision diagnostics,
face enrollment management, and natural-language routing into the Multi-Agent Orchestrator.
"""
import difflib

from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import NAMED_POSES

KNOWN_SLASH_COMMANDS = [
    "/help", "/status", "/pose", "/home", "/look", "/look_up", "/rest", "/look_front",
    "/look_down", "/track_ready", "/dog_sit", "/center", "/servo", "/move", "/wave",
    "/nod", "/grip", "/rgb", "/action", "/scenario", "/calibrate", "/estop",
    "/torque", "/see", "/describe", "/vlm", "/enroll", "/faces", "/forget",
    "/track", "/find", "/search", "/dog", "/quit",
]


HELP_TEXT = """🤖 DofbotAgent Multi-Agent Commands:
  /status                 - Robot connection, pose, GPU vision backend, camera FPS & enrolled faces
  /pose                   - Read current 6-DOF servo angles from DOFBOT
  /home | /look | /look_up | /dog_sit | /rest - Move to preset poses (also: look_front, look_down, track_ready)
  /servo <1-6> <angle>    - Move a single servo (e.g. /servo 1 120)
  /move <a1..a6> [ms]     - Move all 6 servos safely (e.g. /move 90 120 35 50 90 30 800)
  /wave | /nod            - Run expressive wave or nod gesture
  /grip <open|close>      - Open or close gripper (servo 6)
  /rgb <off|red|green|blue|yellow> - Set expansion board RGB LED
  /action <0-20>          - Run pre-created action group (0 stops)
  /scenario <name> [on|off] - Run onboard scenario (face_follow, color_track_red/green/blue/yellow, gesture_action, gesture_stack, snake, garbage, standard)
  /calibrate [1-6]        - Calibrate servo midpoint offset (omit ID for all)
  /estop | /torque on     - Emergency stop (disable torque) / re-enable torque
  /see                    - Grab a frame & run GPU YOLO11-pose + YuNet/SFace + object detection
  /describe | /vlm <q>    - Ask local RTX 3080 Ti VLM (qwen3.5:4b) what the camera sees
  /enroll <name>          - Enroll the face in view into the local SFace database
  /faces | /forget <name> - List or delete locally enrolled face identities
  /find [object|name]     - Smooth room search that immediately follows recognized faces, humans, or objects
  /track [name|stop]      - Start/stop damped, hysteresis-locked facial recognition tracking
  /dog [on|stop]          - Sitting Dog Mode: looks around at humans & things with curious head-tilts
  <natural language>      - Ask in plain English (planned via Gemini -> local 16GB Ollama)"""


class DofbotCommandRouter:
    """Unified router for CLI, Gemina SubAgentPlugin, and chat integrations."""

    def __init__(self, orchestrator: DofbotMultiAgentOrchestrator):
        self.orchestrator = orchestrator

    def execute_text(self, text: str, tracer: PipelineTracer | None = None) -> str:
        raw = text.strip()
        low = raw.lower()

        if not raw or low in ("/help", "help", "?"):
            return HELP_TEXT

        if low in ("/status", "status"):
            h = self.orchestrator.health_status()
            return (
                f"{h['ticker_line']}\n"
                f"  • Vision Backend : {h['vision_backend']}\n"
                f"  • Video Stream   : {self.orchestrator.config.video_feed_url}\n"
                f"  • Named Poses    : {', '.join(sorted(NAMED_POSES.keys()))}"
            )

        if low in ("/faces", "faces", "list faces"):
            names = self.orchestrator.recognizer.enrolled_names()
            if not names:
                return "No faces enrolled yet. Look at the DOFBOT camera and run `/enroll <name>`."
            return f"Enrolled face identities ({len(names)}): {', '.join(names)}"

        if low.startswith("/forget "):
            name = raw.split(None, 1)[1].strip()
            ok = self.orchestrator.recognizer.delete_identity(name)
            return f"✅ Deleted '{name}' from face DB." if ok else f"Identity '{name}' not found."

        if low in ("/describe", "describe", "describe the room", "what do you see"):
            return self.orchestrator.describe_live_scene(tracer=tracer)

        if low.startswith("/vlm "):
            question = raw.split(None, 1)[1].strip()
            return self.orchestrator.describe_live_scene(question=question, tracer=tracer)

        if low in ("/see", "see", "snapshot"):
            vstate, _ = self.orchestrator.perception.perceive_live(tracer=tracer)
            if not vstate.stream_connected:
                return f"❌ {vstate.note}"
            parts = []
            if vstate.faces:
                parts.append(
                    "faces=" + ", ".join(
                        f"{f.identity}(sim={f.similarity:.2f}, {f.w}x{f.h}@{int(f.cx)},{int(f.cy)})"
                        for f in vstate.faces
                    )
                )
            if vstate.humans:
                parts.append(
                    "humans=" + ", ".join(
                        f"pose(conf={h.confidence:.2f}, head@{int(h.head_cx)},{int(h.head_cy)}"
                        f"{', WAVING' if h.is_waving else ''})"
                        for h in vstate.humans
                    )
                )
            if vstate.objects:
                parts.append(
                    "objects=" + ", ".join(
                        f"{o.label}(conf={o.confidence:.2f}@{int(o.cx)},{int(o.cy)})"
                        for o in vstate.objects[:5]
                    )
                )
            if not parts:
                return f"📷 Connected ({vstate.frame_width}x{vstate.frame_height}, {vstate.backend} on {vstate.device}): no faces, humans, or objects detected."
            return f"📷 [{vstate.backend} on {vstate.device}] " + " | ".join(parts)

        # Never send mistyped /slash commands to the LLM planner
        if raw.startswith("/"):
            cmd_token = low.split()[0]
            if cmd_token not in KNOWN_SLASH_COMMANDS:
                matches = difflib.get_close_matches(cmd_token, KNOWN_SLASH_COMMANDS, n=2, cutoff=0.5)
                hint = f" Did you mean {', '.join(matches)}?" if matches else ""
                return f"❓ Unknown command '{cmd_token}'.{hint} Type `/help` to list commands."

        result = self.orchestrator.execute_text(raw, tracer=tracer)
        return result.message
