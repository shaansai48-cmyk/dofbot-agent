# Changelog

All notable changes to `dofbot-agent` will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-05
### Added
- **5-Agent Clean/Hexagonal Architecture:**
  - L1a `PerceptionAgent`: MJPEG stream extraction (`http://<host>:6500/video_feed`), GPU **YOLO11n-pose** 17-keypoint human/sofa/wave detection, and **YuNet + SFace CUDA** (`onnxruntime-gpu`) 128-D local facial recognition with persistent enrollment DB.
  - L1b `SceneUnderstandingAgent`: Local **Ollama VLM** (`qwen3.5:4b`) scene description and visual Q&A (`/describe`, `/vlm`).
  - L2 `PlannerAgent`: Deterministic fast-path parser, Visual Servoing PID controller, multi-elevation autonomous `HumanSearchSweep`, and optional structured LLM planning (`gemini` → local `ollama` failover).
  - L3 `SafetyAgent` & `SafetyGuardrailEngine`: Hard joint envelopes (`S1..S4, S6 ∈ [0, 180]`, `S5 ∈ [0, 270]`), velocity anti-slamming duration floor, runaway LLM step cap, and E-STOP torque lockout.
  - L4 `ExecutorAgent` & `YahboomTCPClient`: Byte-exact Yahboom TCP port `6000` framing + automatic HTTP `/init` handshake, startup torque sync, and `SimulatedDofbotClient` for offline testing.
- **Universal AI Harness Support:**
  - Standards-compliant **MCP stdio server** (`dofbot-mcp`) exposing 11 typed tools.
  - Native **Antigravity** plugin bundle (`.agents/plugins/dofbot-agent/`).
  - Native **Amazon Kiro** MCP & steering config (`.kiro/`).
  - Root `.mcp.json`, `AGENTS.md`, `GEMINI.md`, and optional `gemina` `SubAgentPlugin` adapter.
- **Interactive CLIs:** `dofbot-agent`, `dofbot-vision` (with clickable HUD controls, click-to-look, live skeletons, and autonomous human search), `dofbot-mcp`, and `dofbot-download-models`.
