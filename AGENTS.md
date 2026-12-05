# AGENTS.md — Universal AI Harness Instructions (`dofbot-agent`)

This repository provides a **5-agent Yahboom DOFBOT 6-DOF robot arm controller**, GPU-accelerated vision pipeline (**YOLO11-pose + YuNet/SFace CUDA + Ollama VLM**), and a **Model Context Protocol (MCP)** stdio server (`dofbot-mcp`).

## Harness Integration Summary
- **MCP Server:** `dofbot-mcp --no-llm` (stdio JSON-RPC 2.0) — exposes 14 robotics, vision, dog-mode & voice tools (`dofbot_status`, `dofbot_move_joints`, `dofbot_move_servo`, `dofbot_pose`, `dofbot_rgb`, `dofbot_estop`, `dofbot_torque_on`, `dofbot_see`, `dofbot_describe_scene`, `dofbot_face_manage`, `dofbot_dog_mode`, `dofbot_calculate_visual_motion`, `dofbot_speak`, `dofbot_command`).
- **Antigravity (`agy`):** Native plugin bundle at `.agents/plugins/dofbot-agent/` (auto-discovered in workspace or installable via `agy plugin install`).
- **Amazon Kiro:** Ready-to-use `.kiro/settings/mcp.json` and `.kiro/steering/dofbot-agent.md`.
- **Claude Code / Cursor:** Ready-to-use root `.mcp.json`.

## Mandatory Safety Rules for AI Agents
1. **Never bypass L3 Safety Guardrails** (`dofbotagent/domain/guardrails.py`): servos `1..4, 6` must remain in `[0°, 180°]` and wrist servo `5` in `[0°, 270°]`.
2. **Respect E-STOP lockouts:** Once `dofbot_estop` is triggered, do not attempt motion until the user explicitly requests `dofbot_torque_on`.
3. **Check `dofbot_status` first** before running multi-joint moves or tracking, and use `--dry-run` (`DOFBOT_DRY_RUN=true`) when developing or testing without a physical robot connected.
4. **Never commit secrets or large weights:** `.env`, `*.onnx`, `*.pt`, `*.jsonl`, and enrolled face crops (`data/faces/*.jpg`) are gitignored.

## Verification
Run the full offline test suite before committing changes:
```bash
python -m unittest discover -v -s tests
```
