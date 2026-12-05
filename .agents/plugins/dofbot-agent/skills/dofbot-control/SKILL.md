---
name: dofbot-control
description: >-
  Control and inspect a Yahboom DOFBOT 6-DOF AI robot arm (Jetson Nano B01 SUB)
  via MCP tools or CLI: safe joint/servo control, presets, RGB LED, E-STOP,
  MJPEG camera extraction, GPU YOLO11-pose human detection, local facial
  recognition enrollment/tracking, and local Ollama VLM scene understanding.
---

# DOFBOT Multi-Agent Control Runbook

## When to Activate
Activate this skill whenever the user asks to inspect, move, calibrate, enroll faces for, track humans with, or view the camera of a **Yahboom DOFBOT** robot arm.

## Hardware Protocol Reference
The DOFBOT runs Yahboom's `APP_DOFBOT/YahboomArm.py` server on the Jetson Nano:
- `GET http://<DOFBOT_HOST>:6500/init` wakes the single-client TCP server on port `6000`.
- `GET http://<DOFBOT_HOST>:6500/video_feed` serves live 640×480 MJPEG frames.
- TCP port `6000` accepts framed ASCII commands (`$CMD LEN PAYLOAD CHK#`).
- Note: Only one TCP:6000 client can be connected at a time (close the YahboomRobot mobile app before connecting `dofbot-agent` / `dofbot-mcp`).

## Recommended Tool Workflow
1. **Check status:** Call `dofbot_status` to confirm connectivity, live 6-DOF pose, GPU vision backend, and enrolled faces.
2. **Perceive the scene:**
   - Call `dofbot_see` for millisecond GPU **YOLO11-pose** (17 skeleton keypoints, head coordinates, waving detection) + **YuNet/SFace** facial recognition.
   - Call `dofbot_describe_scene` with a question to run the local **Ollama VLM** (`qwen3.5:4b`).
3. **Actuate safely:**
   - Use `dofbot_pose` (`home`, `look_front`, `look_up`, `look_down`, `track_ready`, `dog_sit`, `rest`, `wave`, `nod`, `grip_open`, `grip_close`), `dofbot_move_servo`, `dofbot_move_joints`, or `dofbot_rgb`.
   - Use `dofbot_face_manage` (`find_human`, `find_object`, `track`, `enroll`, `list`, `forget`, `stop`) for smooth serpentine search and hysteresis-locked identity/object tracking.
   - Use `dofbot_dog_mode` (`start`, `stop`, `status`) for sitting-dog companion mode (natural room glances, curious head-tilts at objects & humans, happy greetings).
   - Use `dofbot_calculate_visual_motion` to dynamically calculate FOV-calibrated, distance-damped 6-DOF joints from image-recognition bounding boxes.
   - Call `dofbot_estop` immediately if any unsafe motion occurs; call `dofbot_torque_on` only after confirming the workspace is clear.
