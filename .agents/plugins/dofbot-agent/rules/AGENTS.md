# DOFBOT Robotics Safety & Control Rules

- Always check `dofbot_status` before executing multi-joint motions on a physical robot.
- All motions pass through the deterministic L3 Safety Guardian (`0..180°` for servos 1–4 & 6; `0..270°` for servo 5; anti-slam minimum move duration; hard E-STOP lockout).
- If the user says "stop", "halt", or "freeze", immediately call `dofbot_estop`.
- Never re-enable torque (`dofbot_torque_on`) after an E-STOP without explicit user confirmation.
- For scene understanding ("what do you see?", "who is on the sofa?"), call `dofbot_see` for fast GPU YOLO11-pose/face telemetry or `dofbot_describe_scene` for local Ollama VLM reasoning.
