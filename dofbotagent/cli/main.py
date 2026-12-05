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

from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.application.command_router import DofbotCommandRouter
from dofbotagent.config import DofbotConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gemina Multi-Agent DOFBOT Robot Arm Manager")
    p.add_argument("--host", default=None, help="DOFBOT IP address (default: DOFBOT_HOST or 192.168.50.76)")
    p.add_argument("--tcp-port", type=int, default=None, help="DOFBOT TCP control port (default: 6000)")
    p.add_argument("--video-port", type=int, default=None, help="DOFBOT Flask/MJPEG port (default: 6500)")
    p.add_argument("--dry-run", action="store_true", help="Use built-in 6-DOF simulator instead of live robot")
    p.add_argument("--no-llm", action="store_true", help="Disable LLM planner (deterministic commands only)")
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

    orch = DofbotMultiAgentOrchestrator(config=cfg)
    router = DofbotCommandRouter(orch)

    try:
        if args.command:
            print(router.execute_text(args.command))
            return 0

        print("🤖 Gemina DofbotAgent Multi-Agent Console (type /help or /quit)")
        print("  ", orch.health_status()["ticker_line"])
        while True:
            try:
                line = input("dofbot> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.lower() in ("/quit", "/exit", "quit", "exit"):
                break
            print(router.execute_text(line))
    finally:
        orch.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
