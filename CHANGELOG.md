# Changelog

All notable changes to `dofbot-agent` will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.2.0] - 2026-12-05
### Added
- **Agent Mode Voice & GPU Live Multilingual Speech Translation (Wake Name `"Dofbot"`):**
  - Added [voice_io.py](dofbotagent/infrastructure/voice_io.py) (`DofbotVoiceAssistant`, `DofbotSpeaker`, `LocalWhisperSTT`, `SpeechResult`, `AudioChunkStream`, `open_mic_stream`, `extract_wake_command`).
  - Runs multilingual `faster-whisper small` (`task="translate"`) on RTX GPU (`cuda float16`, with automatic `libcublas.so.12` preloading + verified warmup + CPU `int8` fallback) to auto-detect ANY spoken language and translate live into English commands (~235 ms on RTX 3080 Ti).
  - Supports three seamless mic sources (`--mic-source auto|local|robot` & `/mic auto|local|robot`): laptop PipeWire/ALSA mic (`local`), DOFBOT Jetson USB camera mic (`robot`, via zero-dependency <8 MB relay `scripts/jetson_mic_server.py` on `:6501/audio_feed` or SSH), or automatic detection (`auto`).
  - Wired into `dofbot-agent --voice` (plus `--whisper-model`, `--task translate|transcribe`, `--language`, `--speak`, `/voice on|off`, `/mic`, `/translate on|off`, `/listen`, `/say`), `dofbot-vision --voice`, and MCP tool `dofbot_speak`.
- **Full >90° Downward Vertical Range:**
  - Fixed shoulder-assist kinematics (`pitch_from_horizon ≈ s2 + s3 + s4 - 180`) in `DynamicVisualController`, `VisualServoPID`, and `DogBehaviorEngine` so the camera pitches cleanly down to `-62°` below horizontal (`s3=0, s4=0`, forward shoulder lean down to `66°`).
  - Added deep downward table/floor sniff glances (`dog_sniff_down`) to `DOG_GLANCE_SPOTS`.
- **Interactive Dog Behaviors (Granular Closed-Loop Handshake, Inspect & Hold User-Held Objects):**
  - Added `ActionType.SHAKE_HAND`, `INSPECT`, `HOLD_OBJECT`, `DROP_OBJECT`, close-range YOLO11n-pose hand detection (works even when shoulders are cropped out of frame), and user-held object tagging (`ObjectDetection.is_held_by_hand`).
  - Upgraded Dog Mode handshake and object-hold to a **granular closed-loop visual-servoing FSM** (`align -> approach -> soft_contact -> grasp_close/shake_pump -> lift/release`) that reviews the live camera frame between every small smooth micro-step, performs 2-stage gentle grasping (`S6: 22° -> 92° -> 128°`), aborts cleanly if the user withdraws their hand/object, and preserves closed grip `S6=128°` across subsequent looks until `/drop`.
  - Fixed PipeWire raw PCM capture (`pw-cat --record --raw` + DC-offset removal + DMIC startup warmup), CLI `readline` history, ANSI/punctuation normalization, and instant `"Dofbot"` name/greeting/`say <text>` responses.

## [1.1.0] - 2026-12-05
### Added
- **Dynamic Visual Calculation API (`dofbotagent.domain.visual_engine`):**
  - `DynamicVisualController`, `VisualTargetObservation`, and `VisualMotionCalculation` dynamically calculate smooth 6-DOF motion directly from image recognition data using adaptive EMA smoothing, per-axis hysteresis lock (enter `<= 32 px`, exit `>= 60 px`), optical FOV-to-angle mapping (`58°×44°`), bounding-box distance-adaptive damping, velocity continuation, and move-settle latency compensation.
  - Exposed to AI harnesses via the new `dofbot_calculate_visual_motion` MCP tool.
- **Object Recognition & Follow-on-Find:**
  - Added optional GPU **YOLO11n (`yolo11n.pt`)** COCO object detection + zero-dependency frame-difference motion saliency to `LocalFaceRecognizer` and `PerceptionAgent`.
  - Upgraded Find mode (`/find`, `/find <object>`, `--find-object <label>`) with smooth serpentine room-sweep waypoints and immediate dynamic handoff onto any recognized face, human, or object.
- **Sitting Dog Mode (`dofbotagent.agents.dog_behavior`):**
  - Added `DogBehaviorEngine` (`DogMood`: `curious`, `attentive`, `head_tilt`, `happy`, `inspecting`, `resting`) and `dog_sit` named posture.
  - Natural unhurried room glances, inquisitive wrist-roll head-tilts (`S5 ±22°`) when inspecting objects or spotting people, happy wiggle + green LED greeting for known faces/waves, and calm resting watch with instant wake-up on movement.
  - Wired into `/dog`, `dofbot-vision --dog`, clickable `[DOG]` HUD button (`g` hotkey), and `dofbot_dog_mode` MCP tool.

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
