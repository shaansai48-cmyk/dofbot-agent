#!/usr/bin/env python3
"""
Interactive & One-Shot CLI for DofbotAgent (`dofbot-agent`).
Usage:
    dofbot-agent --host 192.168.50.76
    dofbot-agent --dry-run -c "/wave"
    dofbot-agent --host 192.168.50.76 -c "look forward and turn the LED green"
"""
import argparse
import sys

try:
    import readline  # noqa: F401 - enables arrow-key history & prevents raw ESC sequences in input()
except ImportError:
    pass

from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.application.command_router import DofbotCommandRouter
from dofbotagent.config import DofbotConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dofbot Multi-Agent Robot Arm Manager (Text + Voice Agent Mode)")
    p.add_argument("--host", default=None, help="DOFBOT IP address (default: DOFBOT_HOST or 192.168.50.76)")
    p.add_argument("--tcp-port", type=int, default=None, help="DOFBOT TCP control port (default: 6000)")
    p.add_argument("--video-port", type=int, default=None, help="DOFBOT Flask/MJPEG port (default: 6500)")
    p.add_argument("--dry-run", action="store_true", help="Use built-in 6-DOF simulator instead of live robot")
    p.add_argument("--no-llm", action="store_true", help="Disable LLM planner (deterministic commands only)")
    p.add_argument("--name", default=None, help="Robot wake name (default: dofbot)")
    p.add_argument("--voice", action="store_true", help="Enable Agent Mode microphone (wake name 'Dofbot') + GPU live speech translation + speaker replies")
    p.add_argument("--speak", action="store_true", help="Speak CLI replies aloud via speaker even when typing")
    p.add_argument("--mic-source", choices=["auto", "local", "robot"], default=None, help="Mic source: 'auto' (robot HTTP mic -> laptop mic), 'local' (laptop), or 'robot' (Jetson USB camera mic)")
    p.add_argument("--mic-device", default=None, help="Specific PipeWire node ID/name (e.g. '63') or ALSA device")
    p.add_argument("--whisper-model", default=None, help="Whisper model for GPU STT/translation (default: small; also tiny, base, medium, large-v3)")
    p.add_argument("--task", choices=["translate", "transcribe"], default=None, help="Speech task: 'translate' (any language -> English on GPU) or 'transcribe'")
    p.add_argument("--language", default=None, help="Optional spoken language code (e.g. 'de', 'hi', 'es', 'en'); omit for auto-detect")
    p.add_argument("--no-wake-word", action="store_true", help="Respond to all speech without requiring the wake name 'Dofbot'")
    p.add_argument("-c", "--command", default=None, help="Execute a single command and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = DofbotConfig.from_env()
    if args.host:
        cfg.host = args.host
    if args.tcp_port:
        cfg.tcp_port = args.tcp_port
    if args.video_port:
        cfg.video_port = args.video_port
    if args.dry_run:
        cfg.dry_run = True
    if args.no_llm:
        cfg.enable_llm_planner = False
    if args.name:
        cfg.robot_name = args.name.strip().lower()
    if args.mic_source:
        cfg.voice_mic_source = args.mic_source
    if args.mic_device:
        cfg.voice_mic_device = args.mic_device
    if args.whisper_model:
        cfg.voice_whisper_model = args.whisper_model
    if args.task:
        cfg.voice_task = args.task
    if args.language:
        cfg.voice_language = args.language
    if args.no_wake_word:
        cfg.voice_require_wake_word = False
    if args.voice or args.speak:
        cfg.voice_enabled = True

    orch = DofbotMultiAgentOrchestrator(config=cfg)
    router = DofbotCommandRouter(orch)

    try:
        if not cfg.dry_run:
            try:
                orch.initialize_hardware()
            except Exception as e:
                print(f"[WARN] Hardware init failed: {e}")

        if args.command:
            reply = router.execute_text(args.command)
            print(reply)
            if args.speak or args.voice:
                orch.speak(reply, blocking=True)
            return 0

        print(f"🤖 {cfg.robot_name.title()} Multi-Agent Console (type /help, /voice on, /dog, /shake, or /quit)")
        print("  ", orch.health_status()["ticker_line"])

        if args.voice:
            ok, vmsg = orch.start_voice_mode(on_command=router.execute_text)
            print(("  " if ok else "  [WARN] ") + vmsg)

        while True:
            try:
                line = input(f"{cfg.robot_name}> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.lower() in ("/quit", "/exit", "quit", "exit"):
                break
            reply = router.execute_text(line)
            print(reply)
            # Speak typed replies whenever --speak or /voice on is active (unless /say already spoke it)
            if (args.speak or orch.config.voice_enabled) and not line.lower().startswith(("/say ", "say ", "/voice")):
                orch.speak(reply, blocking=False)
    finally:
        orch.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
