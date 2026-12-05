"""
Configuration for standalone `dofbot-agent` (network endpoints, hardware limits,
visual servoing PID, GPU model paths, and optional LLM/VLM settings).
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DOFBOT_DATA_DIR", str(REPO_ROOT / "data")))
MODELS_DIR = DATA_DIR / "models"
FACES_DIR = DATA_DIR / "faces"


@dataclass
class DofbotConfig:
    host: str = "192.168.50.76"
    tcp_port: int = 6000
    video_port: int = 6500
    dry_run: bool = False
    connect_timeout_s: float = 3.0

    # Hardware angle envelopes per servo (IDs 1..6; servo 5 wrist supports 0..270)
    joint_min: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    joint_max: tuple[int, int, int, int, int, int] = (180, 180, 180, 180, 270, 180)
    min_move_ms: int = 120
    max_move_ms: int = 5000
    max_tracking_step_deg: float = 10.0

    # Visual servoing / Dynamic Visual Calculation API configuration (640x480 camera frame)
    frame_width: int = 640
    frame_height: int = 480
    camera_hfov_deg: float = 58.0
    camera_vfov_deg: float = 44.0
    pid_kp_x: float = 0.036
    pid_ki_x: float = 0.001
    pid_kd_x: float = 0.010
    pid_kp_y: float = 0.042
    pid_ki_y: float = 0.001
    pid_kd_y: float = 0.010
    deadband_px: int = 32
    deadband_enter_px: int = 32
    deadband_exit_px: int = 60
    ema_alpha_min: float = 0.28
    ema_alpha_max: float = 0.58
    camera_latency_s: float = 0.22
    target_memory_s: float = 1.6
    track_interval_s: float = 0.24
    track_move_ms: int = 320

    # Local vision models (YuNet + SFace CUDA + YOLO11n-pose CUDA + YOLO11n objects CUDA + MediaPipe fallback)
    yunet_model_path: str = field(
        default_factory=lambda: str(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    )
    sface_model_path: str = field(
        default_factory=lambda: str(MODELS_DIR / "face_recognition_sface_2021dec.onnx")
    )
    person_model_path: str = field(
        default_factory=lambda: str(MODELS_DIR / "person_detection_mediapipe_2023mar.onnx")
    )
    yolo_pose_model_path: str = field(
        default_factory=lambda: str(MODELS_DIR / "yolo11n-pose.pt")
    )
    yolo_object_model_path: str = field(
        default_factory=lambda: str(MODELS_DIR / "yolo11n.pt")
    )
    use_gpu: bool = True
    face_db_path: str = field(default_factory=lambda: str(FACES_DIR / "embeddings.json"))
    face_score_threshold: float = 0.72
    face_similarity_threshold: float = 0.363
    object_score_threshold: float = 0.42
    motion_saliency_threshold: float = 14.0

    # Optional LLM & VLM settings (Cloud Gemini -> Local Ollama GPU failover)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    ollama_model: str = "qwen2.5-coder:14b"
    vlm_model: str = "qwen3.5:4b"
    enable_llm_planner: bool = True

    # Voice assistant & GPU live speech translation settings (wake name = "dofbot")
    robot_name: str = "dofbot"
    voice_enabled: bool = False
    voice_require_wake_word: bool = True
    voice_mic_source: str = "auto"  # "auto" (robot HTTP mic -> laptop mic), "local" (laptop), or "robot" (Jetson USB mic)
    voice_mic_device: str = ""  # Optional PipeWire node ID/name or ALSA device (blank = auto-select active mic)
    voice_audio_port: int = 6501  # Optional Jetson HTTP raw PCM mic relay port (`scripts/jetson_mic_server.py`)
    jetson_ssh_user: str = "jetson"
    voice_whisper_model: str = "small"  # Multilingual Whisper for GPU live speech translation (tiny/base/small/medium)
    voice_task: str = "translate"  # "translate" (any language -> English live on GPU) or "transcribe"
    voice_language: str | None = None  # None = auto-detect spoken language
    voice_tts_backend: str = "auto"  # "auto" (edge-tts -> spd-say -> espeak), "spd-say", "edge", "none"
    voice_tts_voice: str = "en-US-GuyNeural"
    voice_vad_threshold: float = 0.008

    # Tracing & persistence
    pipeline_trace_path: str = field(
        default_factory=lambda: str(DATA_DIR / "pipeline_trace.jsonl")
    )

    @property
    def init_url(self) -> str:
        return f"http://{self.host}:{self.video_port}/init"

    @property
    def video_feed_url(self) -> str:
        return f"http://{self.host}:{self.video_port}/video_feed"

    @property
    def audio_feed_url(self) -> str:
        return f"http://{self.host}:{self.voice_audio_port}/audio_feed"

    @classmethod
    def from_env(cls) -> "DofbotConfig":
        env_file = REPO_ROOT / ".env"
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=False)
        load_dotenv(override=False)

        def _bool(key: str, default: bool) -> bool:
            raw = os.environ.get(key)
            if raw is None:
                return default
            return raw.strip().lower() in ("1", "true", "yes", "on")

        return cls(
            host=os.environ.get("DOFBOT_HOST", "192.168.50.76"),
            tcp_port=int(os.environ.get("DOFBOT_TCP_PORT", "6000")),
            video_port=int(os.environ.get("DOFBOT_VIDEO_PORT", "6500")),
            dry_run=_bool("DOFBOT_DRY_RUN", False),
            use_gpu=_bool("DOFBOT_USE_GPU", True),
            face_similarity_threshold=float(
                os.environ.get("DOFBOT_FACE_SIMILARITY_THRESHOLD", "0.363")
            ),
            track_interval_s=float(os.environ.get("DOFBOT_TRACK_INTERVAL_S", "0.24")),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get("DOFBOT_GEMINI_MODEL", "gemini-2.5-flash"),
            ollama_model=os.environ.get("DOFBOT_OLLAMA_MODEL", "qwen2.5-coder:14b"),
            vlm_model=os.environ.get("DOFBOT_VLM_MODEL", "qwen3.5:4b"),
            enable_llm_planner=_bool("DOFBOT_ENABLE_LLM_PLANNER", True),
            robot_name=os.environ.get("DOFBOT_NAME", "dofbot").strip().lower() or "dofbot",
            voice_enabled=_bool("DOFBOT_VOICE_ENABLED", False),
            voice_require_wake_word=_bool("DOFBOT_VOICE_WAKE_WORD", True),
            voice_mic_source=os.environ.get("DOFBOT_MIC_SOURCE", "auto"),
            voice_mic_device=os.environ.get("DOFBOT_MIC_DEVICE", ""),
            voice_audio_port=int(os.environ.get("DOFBOT_AUDIO_PORT", "6501")),
            jetson_ssh_user=os.environ.get("DOFBOT_JETSON_USER", "jetson"),
            voice_whisper_model=os.environ.get("DOFBOT_WHISPER_MODEL", "small"),
            voice_task=os.environ.get("DOFBOT_VOICE_TASK", "translate"),
            voice_language=os.environ.get("DOFBOT_VOICE_LANGUAGE") or None,
            voice_tts_backend=os.environ.get("DOFBOT_TTS_BACKEND", "auto"),
            voice_tts_voice=os.environ.get("DOFBOT_TTS_VOICE", "en-US-GuyNeural"),
        )
