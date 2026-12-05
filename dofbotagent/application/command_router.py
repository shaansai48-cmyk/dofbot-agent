"""
Command Router for DofbotAgent: handles slash commands, status/vision diagnostics,
face enrollment management, and natural-language routing into the Multi-Agent Orchestrator.
"""
import difflib
import re

from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import NAMED_POSES

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

KNOWN_SLASH_COMMANDS = [
    "/help", "/status", "/pose", "/home", "/look", "/look_up", "/rest", "/look_front",
    "/look_down", "/track_ready", "/dog_sit", "/dog_sniff_down", "/dog_paw", "/center",
    "/servo", "/move", "/wave", "/nod", "/shake", "/inspect", "/hold", "/drop",
    "/grip", "/rgb", "/action", "/scenario", "/calibrate", "/estop", "/torque",
    "/see", "/describe", "/vlm", "/enroll", "/faces", "/forget",
    "/track", "/find", "/search", "/dog", "/voice", "/mic", "/translate", "/listen", "/say", "/quit",
]


HELP_TEXT = """🤖 Dofbot Multi-Agent Commands:
  /status                 - Robot connection, pose, GPU vision backend, voice state & enrolled faces
  /pose                   - Read current 6-DOF servo angles from DOFBOT
  /home | /look | /look_up | /look_down | /dog_sit | /dog_sniff_down | /rest - Preset poses
  /servo <1-6> <angle>    - Move a single servo (e.g. /servo 1 120)
  /move <a1..a6> [ms]     - Move all 6 servos safely (e.g. /move 90 118 28 48 90 35 800)
  /wave | /nod | /shake   - Friendly wave, nod, or offer paw & shake hands
  /inspect                - Lean forward & down (>90° pitch) to sniff/inspect object or hand
  /hold | /drop           - Reach out & gently hold a given object, or gently release it
  /grip <open|close>      - Open or close gripper (servo 6)
  /rgb <off|red|green|blue|yellow> - Set expansion board RGB LED
  /action <0-20>          - Run pre-created action group (0 stops)
  /scenario <name> [on|off] - Run onboard scenario (face_follow, color_track_*, gesture_*, snake, garbage, standard)
  /calibrate [1-6]        - Calibrate servo midpoint offset (omit ID for all)
  /estop | /torque on     - Emergency stop (disable torque) / re-enable torque
  /see                    - Grab a frame & run GPU YOLO11-pose + YuNet/SFace + object detection
  /describe | /vlm <q>    - Ask local RTX 3080 Ti VLM (qwen3.5:4b) what the camera sees
  /enroll <name>          - Enroll the face in view into the local SFace database
  /faces | /forget <name> - List or delete locally enrolled face identities
  /find [object|name]     - Smooth room search that immediately follows recognized faces, humans, or objects
  /track [name|stop]      - Start/stop damped, hysteresis-locked facial recognition tracking
  /dog [on|stop]          - Sitting Dog Mode: looks up/down around humans & things, shakes hands, inspects & holds objects
  /voice [on|off]         - Toggle Agent Mode microphone (wake name: 'Dofbot') + GPU live speech translation
  /mic <auto|local|robot> - Switch audio input between laptop mic, DOFBOT USB camera mic, or auto
  /translate <on|off>     - Toggle live multilingual GPU speech translation (any language -> English)
  /listen                 - Push-to-talk: listen for one spoken command right now
  /say <text>             - Make Dofbot speak aloud via speaker
  <natural language>      - Ask in plain English (planned via Gemini -> local 16GB Ollama)"""


class DofbotCommandRouter:
    """Unified router for CLI, Gemina SubAgentPlugin, and chat integrations."""

    def __init__(self, orchestrator: DofbotMultiAgentOrchestrator):
        self.orchestrator = orchestrator

    def execute_text(self, text: str, tracer: PipelineTracer | None = None) -> str:
        raw = _ANSI_ESCAPE_RE.sub("", text).strip()
        low = raw.lower()
        clean_low = re.sub(r"[?!.,]+$", "", low).strip()

        if not raw or clean_low in ("/help", "help", "?"):
            return HELP_TEXT

        if clean_low in ("/status", "status"):
            h = self.orchestrator.health_status()
            return (
                f"{h['ticker_line']}\n"
                f"  • Robot Name     : {h['robot_name'].title()}\n"
                f"  • Vision Backend : {h['vision_backend']}\n"
                f"  • Voice / TTS    : {'LISTENING' if h['voice_active'] else 'OFF'} "
                f"(mic={h['active_mic']}, stt={h['whisper_model']}/{h['voice_task']}, speaker={h['speaker_backend']})\n"
                f"  • Holding Object : {h['held_object_label'] or 'None'}\n"
                f"  • Video Stream   : {self.orchestrator.config.video_feed_url}\n"
                f"  • Named Poses    : {', '.join(sorted(NAMED_POSES.keys()))}"
            )

        if clean_low in ("/voice", "/voice on", "voice on", "start voice", "listen to me"):
            _ok, msg = self.orchestrator.start_voice_mode(on_command=self.execute_text)
            return msg

        if clean_low in ("/voice off", "/voice stop", "voice off", "stop voice", "mute"):
            return self.orchestrator.stop_voice_mode()

        if clean_low.startswith("/mic"):
            from dofbotagent.infrastructure.voice_io import list_pipewire_mics

            parts = raw.split()
            if len(parts) >= 2 and parts[1].lower() == "list":
                mics = list_pipewire_mics()
                if not mics:
                    return "🎙️ No PipeWire mic nodes detected (`wpctl` unavailable)."
                lines = [
                    f"  {'*' if is_def else ' '} #{nid}: {desc}"
                    for nid, desc, is_def in mics
                ]
                return "🎙️ Available laptop mics (select with `/mic device <id>`):\n" + "\n".join(lines)
            if len(parts) >= 3 and parts[1].lower() == "device":
                dev = " ".join(parts[2:]).strip()
                was_on = bool(self.orchestrator.voice_assistant and self.orchestrator.voice_assistant.is_running)
                if was_on:
                    self.orchestrator.stop_voice_mode()
                self.orchestrator.config.voice_mic_device = dev
                self.orchestrator.config.voice_mic_source = "local"
                if was_on:
                    _ok, msg = self.orchestrator.start_voice_mode(on_command=self.execute_text)
                    return msg
                return f"🎙️ Mic device set to `{dev}` (run `/voice on` to start)."
            if len(parts) < 2 or parts[1].lower() not in ("auto", "local", "robot"):
                return (
                    f"🎙️ Current mic source: `{self.orchestrator.config.voice_mic_source}` "
                    f"(active: `{self.orchestrator.health_status()['active_mic']}`). "
                    f"Usage: `/mic <auto|local|robot|list|device <id>>`"
                )
            new_src = parts[1].lower()
            was_on = bool(self.orchestrator.voice_assistant and self.orchestrator.voice_assistant.is_running)
            if was_on:
                self.orchestrator.stop_voice_mode()
            self.orchestrator.config.voice_mic_source = new_src
            if was_on:
                _ok, msg = self.orchestrator.start_voice_mode(on_command=self.execute_text)
                return msg
            return f"🎙️ Mic source set to `{new_src}` (run `/voice on` or `/listen` to start)."

        if clean_low.startswith("/translate"):
            parts = clean_low.split()
            if len(parts) < 2 or parts[1] not in ("on", "off"):
                return (
                    f"🌐 Live GPU speech translation is currently `{self.orchestrator.config.voice_task}` "
                    f"(model=`{self.orchestrator.config.voice_whisper_model}`). Usage: `/translate <on|off>`"
                )
            self.orchestrator.config.voice_task = "translate" if parts[1] == "on" else "transcribe"
            return (
                f"🌐 Speech task set to `{self.orchestrator.config.voice_task}` "
                f"({'any spoken language -> English live on GPU' if parts[1] == 'on' else 'same-language transcription'})."
            )

        if clean_low in ("/listen", "listen"):
            from dofbotagent.infrastructure.voice_io import DofbotVoiceAssistant

            va = self.orchestrator.voice_assistant or DofbotVoiceAssistant(
                self.orchestrator.config,
                on_command=self.execute_text,
                speaker=self.orchestrator.speaker,
            )
            heard, reply = va.listen_once()
            return f"🎤 Heard: \"{heard}\"\n{reply}" if heard else reply

        if low.startswith("/say ") or re.match(r"^(?:say|speak)\s+", low):
            phrase = re.sub(r"^(?:/say|say|speak)\s+", "", raw, count=1, flags=re.IGNORECASE).strip()
            if not phrase:
                return "Usage: `/say <text>`"
            ok = self.orchestrator.speak(phrase, blocking=False)
            name = self.orchestrator.config.robot_name.title()
            return f"🔊 {name} says: \"{phrase}\"" if ok else f"🔇 No TTS speaker available ({self.orchestrator.speaker.backend})."

        if clean_low in (
            "what is your name",
            "who are you",
            "what's your name",
            "whats your name",
            "tell me your name",
            "your name",
        ):
            name = self.orchestrator.config.robot_name.title()
            return f"🤖 Hi! My name is {name}, your 6-DOF robot companion!"

        if clean_low in (
            "hi",
            "hello",
            "hey",
            "hey dofbot",
            "hi dofbot",
            "hello dofbot",
            "good morning",
            "good afternoon",
            "good evening",
        ):
            name = self.orchestrator.config.robot_name.title()
            return (
                f"🤖 Hi! I'm {name}. Try `/dog`, `shake hands`, `inspect`, `hold this`, "
                f"`/wave`, or `/voice on` to talk to me!"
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
