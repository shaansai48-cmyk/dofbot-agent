---
inclusion: always
---

# Kiro Steering — DofbotAgent Robotics Harness

You have access to the `dofbot-agent` MCP server (`.kiro/settings/mcp.json`) for controlling a **Yahboom DOFBOT 6-DOF AI Robot Arm** (Jetson Nano B01 SUB) with local GPU perception (**YOLO11-pose + YuNet/SFace CUDA + Ollama VLM**).

## Operational Guidelines
- Always call `dofbot_status` first when starting a robotics session.
- Read-only perception tools (`dofbot_status`, `dofbot_see`, `dofbot_describe_scene`) are safe to call freely.
- Before calling motion tools (`dofbot_move_joints`, `dofbot_move_servo`, `dofbot_pose`, `dofbot_face_manage`), verify `estop_active` is `false` and keep joint targets inside hardware envelopes (`S1..S4, S6 ∈ [0, 180]`, `S5 ∈ [0, 270]`).
- Immediately invoke `dofbot_estop` on any user stop/halt command.
- Use `DOFBOT_DRY_RUN=true` for offline simulator testing without physical hardware.
