# 🤖 dofbot-agent

[![CI](https://github.com/shaansai48-cmyk/dofbot-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/shaansai48-cmyk/dofbot-agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-JSON--RPC%202.0-purple.svg)](#importing-into-ai-harnesses)

**Multi-agent controller, local CUDA GPU vision tracker, local VLM scene agent, and universal MCP server for the Yahboom DOFBOT 6-DOF AI Eye-on-Hand Robot Arm (Jetson Nano B01 SUB).**

Zero firmware or robot-side code changes required — talks natively to Yahboom's built-in `APP_DOFBOT/YahboomArm.py` server over Wi-Fi/LAN (`HTTP :6500` MJPEG camera + `/init`, `TCP :6000` framed servo protocol) and imports cleanly into **Google Antigravity**, **Amazon Kiro**, **Claude Code**, **Cursor**, **Gemina**, or any MCP-compatible AI harness.

---

## Architecture

```mermaid
flowchart LR
    HARNESS["AI Harnesses\nAntigravity · Kiro · Claude Code · Cursor · CLI"] -->|MCP stdio / CLI / Plugin| ORCH
    CAM["DOFBOT Camera\nHTTP :6500/video_feed\n(MJPEG 640x480)"] --> L1A
    CAM --> L1B

    subgraph ORCH["DofbotMultiAgentOrchestrator (Clean/Hexagonal + PipelineTracer)"]
        L1A["Agent 1a (L1): PerceptionAgent\nRTX CUDA YOLO11n-pose (17 keypoints)\n+ YuNet + SFace CUDA 128-D Recognition"]
        L1B["Agent 1b (L1): SceneUnderstandingAgent\nLocal Ollama VLM (qwen3.5:4b)\nVisual Q&A & Room Description"]
        L2["Agent 2 (L2): PlannerAgent\nDeterministic Fast-Path +\nVisual Servoing PID + Human Search Sweep +\nOptional Gemini / Ollama LLM"]
        L3["Agent 3 (L3): SafetyAgent\nHard Joint Bounds, Anti-Slam Speed Cap,\nLLM Step Cap & E-STOP Torque Lockout"]
        L4["Agent 4 (L4): ExecutorAgent\nYahboom TCP:6000 Protocol Framer +\nStartup Torque Sync + Simulator"]
    end

    L1A -->|"VisionState (faces, poses, head coords, waving)"| L2
    L2 -->|"MotionPlan (6-DOF steps)"| L3
    L3 -->|"SafetyVerdict (APPROVED / CLAMPED / VETOED)"| L4
    L4 -->|"TCP :6000 ($05..., $04..., $09...)"| ARM["Yahboom DOFBOT\n(Jetson Nano B01 SUB)"]
```

### Key Features
- **5 Specialized Agents with Deterministic Guardrails:** L3 `SafetyAgent` enforces physical servo limits (`S1..S4, S6 ∈ [0°, 180°]`, `S5 ∈ [0°, 270°]`), minimum move durations to prevent slamming, runaway LLM step limits, and hard E-STOP lockouts before any command reaches hardware.
- **GPU-Accelerated Local Vision (Measured on RTX 3080 Ti Laptop GPU):**
  - **YOLO11n-pose (`cuda:0`):** `5.74 ms/frame` — detects seated/sideways/standing humans with 17 COCO skeleton keypoints, exact nose/eye/ear head targeting, and raised-hand wave-back detection.
  - **YOLO11n Objects (`cuda:0`) + Motion Saliency:** Detects 79 everyday COCO objects (`cup`, `bottle`, `cell phone`, `book`, etc.) plus zero-dependency motion saliency for Follow-Object and Dog Mode.
  - **SFace 128-D Face Recognition (`ONNX Runtime CUDAExecutionProvider`):** `0.80 ms/face` — enrolls and identifies specific people locally in `data/faces/embeddings.json` (with automatic CPU fallback).
  - **Local Ollama VLM (`qwen3.5:4b`):** Live scene understanding (`/describe`, `/vlm <question>`) completely offline on your local GPU.
- **Dynamic Visual Calculation API (`DynamicVisualController`):** Eliminates tracking jitter/oscillation via adaptive EMA smoothing, per-axis hysteresis lock (enter `<= 32 px`, stay locked until `>= 60 px`), optical FOV-to-angle mapping (`58°×44°`), bounding-box distance-adaptive damping, and move-settle latency compensation. Also exposed as the `dofbot_calculate_visual_motion` MCP tool.
- **Smooth Search & Follow-on-Find:** Gentle serpentine multi-elevation room search that immediately transitions onto recognized faces, humans, or objects (`/find` or `/find cup`) on the very next camera move.
- **Sitting Dog Mode (`/dog`, `--dog`, `[DOG]` HUD button, `dofbot_dog_mode`):** Lifelike companion behavior where **Dofbot** sits upright like a dog, looks across a full vertical range (up at standing humans down to `-62°` below horizontal to sniff the table/paws), performs inquisitive wrist-roll head-tilts (`S5 ±22°`), **shakes hands** (`/shake` or when you extend a hand), **inspects objects/hands** (`/inspect`), and **tries holding an object if given** (`/hold` / `/drop`, preserving grip across looks!).
- **Agent Mode Voice & GPU Live Speech Translation (Wake Name `"Dofbot"`):** Run `dofbot-agent --voice` (or `/voice on`) to speak to **Dofbot** in **any language** — multilingual `faster-whisper small` runs live on your RTX GPU (`task=translate`, auto-detecting language and translating straight into English commands!) with natural TTS speaker replies (`edge-tts` / `spd-say`).
  - **Flexible Mic Sources (`--mic-source auto|local|robot` or `/mic local|robot|auto`):** Use your **laptop mic** (`local`) directly, or stream DOFBOT's built-in USB camera mic (`plughw:2,0`) from the Jetson Nano via the <8 MB stdlib relay [`scripts/jetson_mic_server.py`](./scripts/jetson_mic_server.py) (`http://<host>:6501/audio_feed`) or SSH so the Jetson never runs out of its 4 GB RAM.
- **Interactive Vision HUD (`dofbot-vision`):** Real clickable on-screen `< > ^ v` arrow pad, `FIND`/`TRACK`/`ENROLL`/`WAVE`/`HOME`/`E-STOP`/`DOG` buttons, stability lock ring, Arrow/WASD steering, and optical click-to-look.
- **Universal AI Harness Integration:** Native **MCP stdio server** (`dofbot-mcp`), **Antigravity plugin bundle**, **Kiro MCP & steering config**, **Claude/Cursor `.mcp.json`**, and **offline 6-DOF simulator (`--dry-run`)**.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/shaansai48-cmyk/dofbot-agent.git
cd dofbot-agent
python3 -m venv .venv
source .venv/bin/activate

# Core install (CPU OpenCV + CLI + MCP server)
pip install -e .

# Optional: NVIDIA CUDA GPU acceleration (YOLO11-pose + ONNX Runtime GPU) & LLM/VLM support
pip install -e ".[all]"
```

### 2. Download Local Vision Models
```bash
dofbot-download-models --with-yolo
```
*(Downloads YuNet, SFace, MediaPipe Person ONNX, and YOLO11n-pose into `data/models/` — gitignored automatically.)*

### 3. Configure Environment
```bash
cp .env.example .env
# Edit DOFBOT_HOST (e.g., 192.168.50.76) in .env
```

### 4. Run
```bash
# Voice-enabled Agent Mode + GPU live speech translation (speak ANY language: "Hey Dofbot, ...")
# Uses --mic-source auto (Jetson mic relay :6501 if running, else laptop mic)
dofbot-agent --host 192.168.50.76 --voice

# Force laptop mic or DOFBOT's Jetson USB camera mic explicitly
dofbot-agent --host 192.168.50.76 --voice --mic-source local
dofbot-agent --host 192.168.50.76 --voice --mic-source robot

# Optional on the Jetson Nano (0 pip deps, <8 MB RAM) to stream the robot's USB camera mic:
# python3 scripts/jetson_mic_server.py --port 6501 --device plughw:2,0

# Sitting Dog Mode with live HUD + optional voice ("Dofbot" listens & speaks!)
dofbot-vision --host 192.168.50.76 --dog --voice

# Live camera + smooth Find & Follow (humans, faces, or specific objects like --find-object cup)
dofbot-vision --host 192.168.50.76 --find --greet

# Interactive multi-agent CLI console
dofbot-agent --host 192.168.50.76

# Offline dry-run simulator (no robot required!)
dofbot-agent --dry-run
dofbot-vision --source 0 --dry-run --track
```

---

## Importing Into AI Harnesses

`dofbot-agent` ships with ready-to-use configs for major AI coding & agent harnesses via the **Model Context Protocol (MCP)** (`dofbot-mcp`) and **AgentSkills (`SKILL.md`)**.

### Google Antigravity (`agy`)
This repo includes a native Antigravity plugin bundle at [`.agents/plugins/dofbot-agent/`](./.agents/plugins/dofbot-agent/):
- **Workspace auto-discovery:** Open this repo in Antigravity — `.agents/plugins/dofbot-agent/` (`plugin.json`, `mcp_config.json`, `rules/AGENTS.md`, `skills/dofbot-control/SKILL.md`) is discovered automatically.
- **Global MCP registration:** Add to `~/.gemini/config/mcp_config.json`:
  ```json
  {
    "mcpServers": {
      "dofbot-agent": {
        "command": "/path/to/dofbot-agent/.venv/bin/dofbot-mcp",
        "args": ["--no-llm"],
        "env": {
          "DOFBOT_HOST": "192.168.50.76",
          "DOFBOT_DRY_RUN": "false"
        }
      }
    }
  }
  ```

### Amazon Kiro
Ready-to-use Kiro configuration is included at [`.kiro/settings/mcp.json`](./.kiro/settings/mcp.json) and [`.kiro/steering/dofbot-agent.md`](./.kiro/steering/dofbot-agent.md):
- Open this repository in Kiro, or copy `.kiro/settings/mcp.json` into `~/.kiro/settings/mcp.json` (updating `command` to your virtualenv's `dofbot-mcp` path if not on global `PATH`).
- Read-only perception tools (`dofbot_status`, `dofbot_see`, `dofbot_describe_scene`) are pre-listed in `autoApprove`; motion tools prompt for approval by default.

### Claude Code / Cursor / Any MCP Client
Root [`.mcp.json`](./.mcp.json) is pre-configured for Claude Code and Cursor:
```json
{
  "mcpServers": {
    "dofbot-agent": {
      "command": "dofbot-mcp",
      "args": ["--no-llm"],
      "env": {
        "DOFBOT_HOST": "192.168.50.76",
        "DOFBOT_DRY_RUN": "false"
      }
    }
  }
}
```

### Python / Gemina Framework
```python
from dofbotagent import DofbotConfig, create_dofbot_agent

agent = create_dofbot_agent(DofbotConfig(host="192.168.50.76", dry_run=True))
print(agent.health_status()["ticker_line"])
print(agent.handle_message("/wave"))
print(agent.handle_message("/see"))
```

---

## MCP Tools Exposed by `dofbot-mcp`

| Tool | Safety Tier | Description |
| :--- | :--- | :--- |
| `dofbot_status` | Read-only | Connection state, live 6-DOF pose, GPU vision backend, camera FPS, enrolled faces |
| `dofbot_see` | Read-only | Grab live frame & run GPU YOLO11-pose + YuNet/SFace detection |
| `dofbot_describe_scene` | Read-only | Ask local Ollama VLM (`qwen3.5:4b`) to describe or answer questions about the live view |
| `dofbot_pose` | Actuation | Move to named pose (`home`, `look_front`, `look_up`, `look_down`, `track_ready`, `dog_sit`, `dog_sniff_down`, `dog_paw`, `rest`) or gesture (`wave`, `nod`, `shake`, `inspect`, `hold`, `drop`, `grip_open`, `grip_close`) |
| `dofbot_move_servo` | Actuation | Move a single servo (`1..6`) with L3 safety clamping |
| `dofbot_move_joints` | Actuation | Move all 6 servos synchronously `[s1..s6]` with anti-slam duration check |
| `dofbot_rgb` | Actuation | Set expansion board RGB LED (`off`, `red`, `green`, `blue`, `yellow`) |
| `dofbot_face_manage` | Mixed | `list`, `enroll`, `forget`, `track`, `find_human`, `find_object`, `stop` |
| `dofbot_dog_mode` | Actuation | `start`, `stop`, `status`, `shake`, `inspect`, `hold`, or `drop` for Sitting Dog Mode |
| `dofbot_speak` | Audio | Speak a reply aloud through Dofbot's TTS speaker |
| `dofbot_calculate_visual_motion` | Read-only / Mixed | Dynamic Visual Calculation API: computes FOV error, distance-adaptive gain, lock state & joints from bbox data (optional `apply=true`) |
| `dofbot_command` | Mixed | Run any slash command or natural-language instruction |
| `dofbot_estop` | Safety | Immediately stop tracking & disable hardware servo torque (`$090300c#`) |
| `dofbot_torque_on` | Safety | Clear E-STOP lockout & re-enable hardware servo torque (`$090310d#`) |

---

## Testing & Verification
```bash
python -m unittest discover -v -s tests
```
All tests run cleanly offline (simulator + local mock MJPEG server + MCP stdio JSON-RPC integration tests).

---

## Hardware & Protocol References
- **Yahboom DOFBOT Jetson Nano Portal:** [yahboom.net/study/Dofbot-Jetson_nano](https://yahboom.net/study/Dofbot-Jetson_nano)
- **Yahboom DOFBOT-SE GitHub:** [github.com/YahboomTechnology/DOFBOT-SE](https://github.com/YahboomTechnology/DOFBOT-SE)
- **OpenCV Model Zoo (YuNet, SFace, MediaPipe Person):** [github.com/opencv/opencv_zoo](https://github.com/opencv/opencv_zoo)
- **Ultralytics YOLO11-Pose:** [docs.ultralytics.com/tasks/pose](https://docs.ultralytics.com/tasks/pose/)
- **Model Context Protocol (MCP):** [modelcontextprotocol.io](https://modelcontextprotocol.io)

## License
[MIT](./LICENSE) — see [SECURITY.md](./SECURITY.md) for physical robotics safety guidelines.
