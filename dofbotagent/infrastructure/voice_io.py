"""
Voice Input (Mic + GPU Live Multilingual Speech Translation + Wake-Word "Dofbot")
& Speaker Output (TTS) for DofbotAgent.

Architecture (Optimal for Jetson Nano B01 4 GB + Host RTX GPU):
- Jetson Nano B01 has only 4 GB shared RAM & Maxwell GPU (no FP16 Tensor Cores), so
  heavy multilingual Whisper translation runs on the host laptop GPU (RTX 3080 Ti FP16 CUDA)
  in ~100–250 ms/utterance, while audio capture supports ALL THREE mic sources seamlessly:
  1. `robot`: Streams 16 kHz PCM (~32 KB/s) from DOFBOT's USB camera mic (`plughw:2,0`)
              via `scripts/jetson_mic_server.py` (`http://<host>:6501/audio_feed`) OR SSH `arecord`.
  2. `local`: Uses the host laptop's PipeWire (`pw-cat --record --raw`) or ALSA (`arecord`) mic.
  3. `auto` : Automatically uses DOFBOT's HTTP mic stream if online, else falls back cleanly
              to the laptop mic!
- Live GPU Speech Translation:
  - Uses multilingual `faster-whisper` (default `small`, CUDA FP16 with automatic `libcublas.so.12`
    preloading + verified warmup + CPU int8 fallback).
  - `task="translate"` auto-detects ANY spoken language (German, Hindi, Telugu, Spanish, French,
    Chinese, Japanese, English, etc.) and translates directly into English commands for Dofbot!
- Wake Name: Responds to "Dofbot" (+ phonetic aliases) with an 8s active follow-up window.
- Speaker TTS: `edge-tts` neural voice with instant offline `spd-say` / `espeak-ng` fallback
  and automatic mic VAD echo-muting while Dofbot speaks.
"""
import asyncio
import collections
import ctypes
import glob
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from dofbotagent.config import DofbotConfig

# Phonetic variants Whisper may output when hearing "Dofbot"
DEFAULT_WAKE_ALIASES: tuple[str, ...] = (
    "dofbot",
    "dof bot",
    "dof-bot",
    "doffbot",
    "doff bot",
    "dovebot",
    "dove bot",
    "duffbot",
    "duff bot",
    "dogbot",
    "dog bot",
    "dotbot",
    "dot bot",
    "dolphbot",
    "dolph bot",
    "docbot",
    "doc bot",
    "dovbot",
    "dov bot",
    "topbot",
    "top bot",
    "toughbot",
    "tough bot",
    "daftbot",
    "daft bot",
    "dubbot",
    "dub bot",
    "d.o.f. bot",
    "d.o.f bot",
)


def list_pipewire_mics() -> list[tuple[str, str, bool]]:
    """Return PipeWire audio input sources as `[(node_id, description, is_default), ...]`."""
    if not shutil.which("wpctl"):
        return []
    try:
        out = subprocess.check_output(["wpctl", "status"], text=True, stderr=subprocess.DEVNULL, timeout=3)
    except Exception:
        return []
    sources: list[tuple[str, str, bool]] = []
    in_audio = False
    in_sources = False
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if line == "Audio":
            in_audio = True
            continue
        if in_audio and line in ("Video", "Settings"):
            break
        if in_audio and "Sources:" in line:
            in_sources = True
            continue
        if in_sources:
            if any(k in line for k in ("Filters:", "Streams:", "Sinks:", "Devices:")):
                break
            m = re.search(r"(\*)?\s*(\d+)\.\s+(.+?)(?:\s+\[vol:.*\])?$", line)
            if m:
                is_def = bool(m.group(1))
                node_id = m.group(2)
                desc = m.group(3).strip()
                sources.append((node_id, desc, is_def))
    return sources


def check_speaker_muted_warning() -> str | None:
    """Return a helpful warning string if the PipeWire default speaker is muted or at 0 volume."""
    if not shutil.which("wpctl"):
        return None
    try:
        out = subprocess.check_output(
            ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
    except Exception:
        return None
    if "MUTED" in out.upper() or out.endswith("0.00"):
        return f"⚠️ Laptop speaker is currently muted ({out}) — unmute it to hear Dofbot speak!"
    return None


def _select_best_pipewire_target(preferred_device: str) -> tuple[str | None, str]:
    """
    Pick the best PipeWire mic target for `pw-cat --record`.
    Avoids silent unplugged 3.5mm analog 'Stereo Microphone' jacks when a built-in
    'Digital Microphone' or USB mic is available!
    """
    if preferred_device.strip():
        return preferred_device.strip(), preferred_device.strip()

    sources = list_pipewire_mics()
    if not sources:
        return None, "default"

    default_src = next((s for s in sources if s[2]), sources[0])
    # If default is an analog 'Stereo Microphone' (commonly an empty 3.5mm jack on laptops),
    # probe it briefly; if it's flatlined (< 0.0007 RMS), prefer Digital / USB Microphone!
    alt_mics = [
        s for s in sources
        if s[0] != default_src[0]
        and any(k in s[1].lower() for k in ("digital microphone", "usb", "webcam", "camera", "array"))
    ]
    if "stereo microphone" in default_src[1].lower() and alt_mics and shutil.which("pw-cat"):
        try:
            proc = subprocess.Popen(
                ["pw-cat", "--record", "--raw", f"--target={default_src[0]}", "--format=s16", "--rate=16000", "--channels=1", "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            try:
                assert proc.stdout is not None
                # Skip 1.1s analog-jack startup transient, then measure 0.3s steady noise floor
                for _ in range(11):
                    proc.stdout.read(3200)
                rms_samples = []
                for _ in range(3):
                    b = proc.stdout.read(3200)
                    if b and len(b) == 3200:
                        arr = np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0
                        arr -= float(np.mean(arr))
                        rms_samples.append(float(np.sqrt(np.mean(arr * arr))))
            finally:
                proc.terminate()
                proc.wait(timeout=1.0)
            if rms_samples and sorted(rms_samples)[len(rms_samples) // 2] < 0.0012:
                chosen = alt_mics[0]
                return chosen[0], f"{chosen[1]} #{chosen[0]}"
        except Exception:
            pass

    return default_src[0], f"{default_src[1]} #{default_src[0]}"

_CT2_CUDA_PRELOADED = False


def _preload_ctranslate2_cuda_libs() -> None:
    """
    Preload pip-bundled CUDA 12 cuBLAS/NVRTC + cuDNN 9 shared libraries so `faster-whisper`
    (`ctranslate2`) runs on GPU seamlessly alongside PyTorch CUDA 13 inside the same virtualenv.
    """
    global _CT2_CUDA_PRELOADED
    if _CT2_CUDA_PRELOADED:
        return
    _CT2_CUDA_PRELOADED = True
    site_pkgs = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
    )
    if not site_pkgs.exists():
        return
    patterns = (
        "cublas/lib/libcublasLt.so.12",
        "cublas/lib/libcublas.so.12",
        "cuda_nvrtc/lib/libnvrtc*.so.12",
        "cudnn/lib/libcudnn*.so.9",
    )
    for pat in patterns:
        for so_path in sorted(glob.glob(str(site_pkgs / pat))):
            try:
                ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            except Exception:
                pass


@dataclass
class SpeechResult:
    """Structured output of GPU live speech recognition / translation."""

    text: str
    detected_language: str = "en"
    language_prob: float = 0.0
    task: str = "translate"
    inference_ms: float = 0.0
    device: str = "cpu"


def extract_wake_command(
    transcript: str,
    *,
    robot_name: str = "dofbot",
    require_wake_word: bool = True,
) -> tuple[bool, str]:
    """
    Check if `transcript` addresses the robot by name (default: 'dofbot').
    Returns `(addressed, cleaned_command)`.
    - Emergency stop phrases (`emergency stop`, `estop`) always pass through for safety.
    - If only the wake word was spoken (e.g. "Hey Dofbot"), returns `(True, "")`.
    """
    raw = transcript.strip()
    if not raw:
        return False, ""

    low = raw.lower()
    if "emergency stop" in low or low in ("estop", "e-stop"):
        return True, "/estop"

    aliases = list(DEFAULT_WAKE_ALIASES)
    clean_name = robot_name.strip().lower()
    if clean_name and clean_name not in aliases:
        aliases.insert(0, clean_name)

    escaped = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    fuzzy_dofbot = r"d[oau][fvpgtlhc]{1,2}[\s-]*b[oau]t"
    pattern = re.compile(
        rf"(?:^|\b)(?:(?:hey|hi|hello|ok|okay|yo|good\s+boy|good\s+dog)\s+)?(?:{escaped}|{fuzzy_dofbot})\b[\s,.:;!?-]*",
        re.IGNORECASE,
    )
    match = pattern.search(raw)
    if match:
        remainder = raw[match.end() :].strip(" ,.!?;:-")
        return True, remainder

    if not require_wake_word:
        return True, raw.strip(" ,.!?;:-")

    return False, ""


def clean_text_for_speech(text: str) -> str:
    """Turn emoji/technical CLI replies into short, natural spoken sentences for Dofbot's speaker."""
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"\[\s*\d+(?:\s*,\s*\d+){5}\s*\]", "", s)
    s = re.sub(r"[`*_#]+", "", s)
    s = re.sub(r"[^\x20-\x7E\n]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > 220:
        parts = re.split(r"(?<=[.!?])\s+", s)
        s = " ".join(parts[:2])[:220].strip()
    return s


class AudioChunkStream:
    """
    Unified 16 kHz mono S16_LE raw PCM reader abstracting:
    - Jetson Nano USB camera mic over HTTP (`http://<host>:6501/audio_feed`)
    - Jetson Nano USB camera mic over SSH (`arecord -D plughw:2,0`)
    - Host laptop PipeWire (`pw-cat --record --raw`) or ALSA (`arecord`) mic
    """

    def __init__(
        self,
        *,
        source_label: str,
        proc: subprocess.Popen | None = None,
        http_resp: requests.Response | None = None,
        warmup_chunks: int = 0,
    ):
        self.source_label = source_label
        self._proc = proc
        self._http_resp = http_resp
        self._http_iter = http_resp.iter_content(chunk_size=3200) if http_resp is not None else None
        self._buf = bytearray()
        self.warmup_chunks = warmup_chunks

    def read_exact(self, nbytes: int) -> bytes:
        if self._proc is not None and self._proc.stdout is not None:
            data = self._proc.stdout.read(nbytes)
            return data if data else b""
        if self._http_iter is not None:
            while len(self._buf) < nbytes:
                try:
                    part = next(self._http_iter)
                except StopIteration:
                    break
                if part:
                    self._buf.extend(part)
            if len(self._buf) < nbytes:
                return b""
            out = bytes(self._buf[:nbytes])
            del self._buf[:nbytes]
            return out
        return b""

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None
        if self._http_resp is not None:
            try:
                self._http_resp.close()
            except Exception:
                pass
            self._http_resp = None
            self._http_iter = None


def open_mic_stream(config: DofbotConfig) -> tuple[AudioChunkStream | None, str]:
    """
    Open the configured microphone stream (`auto`, `robot`, or `local`).
    Returns `(stream, description_or_error)`.
    """
    mode = config.voice_mic_source.strip().lower()

    def _try_robot_http(timeout_s: float) -> AudioChunkStream | None:
        try:
            resp = requests.get(config.audio_feed_url, stream=True, timeout=(timeout_s, 4.0))
            if resp.status_code == 200:
                return AudioChunkStream(
                    source_label=f"robot-http({config.host}:{config.voice_audio_port})",
                    http_resp=resp,
                    warmup_chunks=2,
                )
            resp.close()
        except Exception:
            pass
        return None

    def _try_robot_ssh() -> AudioChunkStream | None:
        if not shutil.which("ssh"):
            return None
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=3",
            f"{config.jetson_ssh_user}@{config.host}",
            "arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -t raw -q -",
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            # Quick check that SSH didn't exit immediately (e.g. auth failed)
            time.sleep(0.35)
            if proc.poll() is not None:
                return None
            return AudioChunkStream(
                source_label=f"robot-ssh({config.host}/plughw:2,0)",
                proc=proc,
                warmup_chunks=3,
            )
        except Exception:
            return None

    def _try_local() -> AudioChunkStream | None:
        if shutil.which("pw-cat"):
            target_id, target_desc = _select_best_pipewire_target(config.voice_mic_device)
            cmd = [
                "pw-cat",
                "--record",
                "--raw",
                "--format=s16",
                "--rate=16000",
                "--channels=1",
            ]
            if target_id:
                cmd.append(f"--target={target_id}")
            cmd.append("-")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            return AudioChunkStream(source_label=f"laptop({target_desc})", proc=proc, warmup_chunks=8)
        if shutil.which("arecord"):
            cmd = [
                "arecord",
                "-f",
                "S16_LE",
                "-r",
                "16000",
                "-c",
                "1",
                "-t",
                "raw",
                "-q",
            ]
            if config.voice_mic_device.strip():
                cmd.extend(["-D", config.voice_mic_device.strip()])
            cmd.append("-")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            return AudioChunkStream(source_label="laptop(arecord)", proc=proc, warmup_chunks=8)
        return None

    if mode == "robot":
        st = _try_robot_http(timeout_s=1.5) or _try_robot_ssh()
        if st is not None:
            return st, st.source_label
        return None, (
            f"Could not connect to robot USB camera mic on {config.host}. "
            f"Either run `python3 scripts/jetson_mic_server.py` on the Jetson (port {config.voice_audio_port}), "
            f"configure passwordless SSH to `{config.jetson_ssh_user}@{config.host}`, or switch to `--mic-source local`."
        )

    if mode == "auto":
        st = _try_robot_http(timeout_s=0.6)
        if st is not None:
            return st, st.source_label
        st = _try_local()
        if st is not None:
            return st, st.source_label
        return None, "Neither robot HTTP mic nor laptop mic (`pw-cat`/`arecord`) is available."

    # Default: "local" laptop microphone
    st = _try_local()
    if st is not None:
        return st, st.source_label
    return None, "No local microphone capture tool found (`pw-cat` or `arecord`)."


class DofbotSpeaker:
    """Thread-safe local TTS speaker for Dofbot (`edge-tts` -> `spd-say` -> `espeak-ng`)."""

    def __init__(self, config: DofbotConfig):
        self.config = config
        self._lock = threading.Lock()
        self.is_speaking: bool = False
        self.last_spoke_until: float = 0.0
        self.backend: str = self._detect_backend()

    def _detect_backend(self) -> str:
        pref = self.config.voice_tts_backend.strip().lower()
        if pref == "none":
            return "none"
        if pref == "edge":
            return "edge-tts" if self._has_edge_tts() else self._offline_fallback()
        if pref in ("spd-say", "espeak-ng", "espeak"):
            return pref if shutil.which(pref) else self._offline_fallback()
        if self._has_edge_tts():
            return "edge-tts"
        return self._offline_fallback()

    @staticmethod
    def _has_edge_tts() -> bool:
        try:
            import edge_tts  # noqa: F401
        except Exception:
            return False
        has_player = bool(shutil.which("pw-play") or shutil.which("aplay") or shutil.which("ffplay"))
        return has_player and bool(shutil.which("ffmpeg"))

    @staticmethod
    def _offline_fallback() -> str:
        for cmd in ("spd-say", "espeak-ng", "espeak"):
            if shutil.which(cmd):
                return cmd
        return "none"

    def speak(self, text: str, *, blocking: bool = True) -> bool:
        """Speak `text` out loud on the speaker. Returns True if audio playback ran."""
        cleaned = clean_text_for_speech(text)
        if not cleaned or self.backend == "none":
            return False

        def _run() -> bool:
            with self._lock:
                self.is_speaking = True
                try:
                    ok = False
                    if self.backend == "edge-tts":
                        ok = self._speak_edge_tts(cleaned)
                        if not ok:
                            ok = self._speak_offline(cleaned)
                    else:
                        ok = self._speak_offline(cleaned)
                    return ok
                finally:
                    self.is_speaking = False
                    self.last_spoke_until = time.monotonic() + 0.35

        if blocking:
            return _run()
        threading.Thread(target=_run, name="dofbot-tts", daemon=True).start()
        return True

    def _speak_edge_tts(self, text: str) -> bool:
        try:
            import edge_tts

            with tempfile.TemporaryDirectory() as tmp:
                mp3_path = Path(tmp) / "reply.mp3"
                wav_path = Path(tmp) / "reply.wav"

                async def _synth() -> None:
                    comm = edge_tts.Communicate(text, voice=self.config.voice_tts_voice)
                    await comm.save(str(mp3_path))

                asyncio.run(_synth())
                if not mp3_path.exists() or mp3_path.stat().st_size == 0:
                    return False

                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), str(wav_path)],
                    check=True,
                    timeout=10,
                )
                player = shutil.which("pw-play") or shutil.which("aplay")
                if not player:
                    return False
                subprocess.run([player, str(wav_path)], check=True, timeout=20)
                return True
        except Exception:
            return False

    def _speak_offline(self, text: str) -> bool:
        cmd_name = self._offline_fallback()
        if cmd_name == "none":
            return False
        try:
            if cmd_name == "spd-say":
                subprocess.run(["spd-say", "--wait", text], check=False, timeout=20)
            else:
                subprocess.run([cmd_name, text], check=False, timeout=20)
            return True
        except Exception:
            return False


class LocalWhisperSTT:
    """
    GPU-accelerated multilingual live speech translation & transcription engine (`faster-whisper`).
    - Preloads CUDA 12 cuBLAS/NVRTC libs for seamless execution on RTX GPUs.
    - Runs a quick inference warmup in `ensure_loaded()` so any CUDA mismatch cleanly falls back to CPU.
    - When `config.voice_task == "translate"`, translates ANY spoken language directly into English!
    """

    INITIAL_PROMPT = (
        "Dofbot, hey Dofbot, dog mode, shake hands, give paw, inspect, hold this, "
        "drop it, wave, nod, home, look up, look down, find human, find cup, track, "
        "what do you see, describe the room, emergency stop."
    )

    def __init__(self, config: DofbotConfig):
        self.config = config
        self._model = None
        self.model_name: str = self._resolve_model_name()
        self.device: str = "uninitialized"

    def _resolve_model_name(self) -> str:
        name = self.config.voice_whisper_model.strip() or "small"
        # English-only (.en) models cannot translate other languages -> upgrade to multilingual equivalent
        if self.config.voice_task.strip().lower() == "translate" and name.endswith(".en"):
            return name[:-3]
        return name

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            if self.config.use_gpu:
                _preload_ctranslate2_cuda_libs()
            from faster_whisper import WhisperModel
        except Exception:
            return False

        self.model_name = self._resolve_model_name()
        attempts: list[tuple[str, str]] = (
            [("cuda", "float16"), ("cpu", "int8")] if self.config.use_gpu else [("cpu", "int8")]
        )
        dummy = np.zeros(4800, dtype=np.float32)  # 0.3s warmup to verify real GPU execution
        for dev, ctype in attempts:
            try:
                model = WhisperModel(self.model_name, device=dev, compute_type=ctype)
                # Verify inference actually works on this device (catches missing libcublas.so.12!)
                segs, _ = model.transcribe(dummy, task="transcribe", language="en", beam_size=1)
                list(segs)
                self._model = model
                self.device = f"{dev} ({ctype})"
                return True
            except Exception:
                self._model = None
        return False

    def transcribe_detailed(
        self,
        audio_f32_16k: np.ndarray,
        *,
        task: str | None = None,
        language: str | None = None,
    ) -> SpeechResult:
        """Run GPU live speech translation (or transcription) and return structured `SpeechResult`."""
        eff_task = (task or self.config.voice_task or "translate").strip().lower()
        if eff_task not in ("translate", "transcribe"):
            eff_task = "translate"

        if audio_f32_16k.size < 1600 or not self.ensure_loaded():
            return SpeechResult(text="", task=eff_task, device=self.device)
        assert self._model is not None

        eff_lang = language if language is not None else self.config.voice_language
        # `.en` models only support language="en" and task="transcribe"
        if self.model_name.endswith(".en"):
            eff_task = "transcribe"
            eff_lang = "en"

        t0 = time.perf_counter()
        try:
            segments, info = self._model.transcribe(
                audio_f32_16k,
                task=eff_task,
                language=eff_lang,
                beam_size=2 if eff_task == "translate" else 1,
                vad_filter=False,  # RMS VAD already segmented the utterance; keeps short "Hey Dofbot" intact
                no_speech_threshold=0.65,
                initial_prompt=self.INITIAL_PROMPT,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return SpeechResult(
                text=text,
                detected_language=getattr(info, "language", "en") or "en",
                language_prob=round(float(getattr(info, "language_probability", 0.0)), 2),
                task=eff_task,
                inference_ms=ms,
                device=self.device,
            )
        except Exception:
            return SpeechResult(text="", task=eff_task, device=self.device)

    def transcribe(self, audio_f32_16k: np.ndarray) -> str:
        """Backwards-compatible helper returning just the translated/transcribed string."""
        return self.transcribe_detailed(audio_f32_16k).text


class DofbotVoiceAssistant:
    """
    Full-duplex voice & live GPU speech-translation controller for Dofbot:
    - Captures audio from laptop mic (`local`), robot USB camera mic (`robot`), or `auto`
    - Runs multilingual Whisper live speech translation on GPU (any language -> English!)
    - Wakes on name "Dofbot" (with 8s active follow-up conversation window)
    - Routes translated English commands through `on_command(cmd_text) -> reply_text`
    - Speaks replies aloud via `DofbotSpeaker` while muting mic VAD to prevent self-triggering.
    """

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 1600  # 100 ms chunks
    CHUNK_BYTES = CHUNK_SAMPLES * 2  # 16-bit signed LE mono

    def __init__(
        self,
        config: DofbotConfig,
        *,
        on_command: Callable[[str], str],
        on_log: Callable[[str], None] | None = None,
        speaker: DofbotSpeaker | None = None,
        stt: LocalWhisperSTT | None = None,
    ):
        self.config = config
        self.on_command = on_command
        self.on_log = on_log or (lambda msg: print(msg, flush=True))
        self.speaker = speaker or DofbotSpeaker(config)
        self.stt = stt or LocalWhisperSTT(config)

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: AudioChunkStream | None = None
        self.active_mic_label: str = "idle"
        self.is_running: bool = False
        self._followup_until: float = 0.0

    def start(self) -> tuple[bool, str]:
        if self.is_running:
            return (
                True,
                f"🎙️ Voice already active (mic={self.active_mic_label}, "
                f"STT={self.stt.model_name}@{self.stt.device}, task={self.config.voice_task}, "
                f"speaker={self.speaker.backend}).",
            )

        if not self.stt.ensure_loaded():
            return False, "Local Whisper STT (`faster-whisper`) not installed. Install with `pip install faster-whisper`."

        stream, desc = open_mic_stream(self.config)
        if stream is None:
            return False, desc

        self._stream = stream
        self.active_mic_label = stream.source_label
        self._stop_evt.clear()
        self.is_running = True
        self._thread = threading.Thread(
            target=self._listen_loop,
            args=(stream,),
            name="dofbot-voice-listener",
            daemon=True,
        )
        self._thread.start()
        wake_note = (
            f"Say '{self.config.robot_name.title()}, <command>' in ANY language"
            if self.config.voice_require_wake_word
            else "Speak in ANY language"
        )
        mute_warn = check_speaker_muted_warning()
        warn_suffix = f"\n  {mute_warn}" if mute_warn else ""
        self.speaker.speak(f"Hi, I am {self.config.robot_name.title()}. Ready to listen!", blocking=False)
        return (
            True,
            f"🎙️ Voice Mode STARTED | mic={self.active_mic_label} | "
            f"GPU STT={self.stt.model_name}@{self.stt.device} ({self.config.voice_task}) | "
            f"speaker={self.speaker.backend}. {wake_note}.{warn_suffix}",
        )

    def stop(self) -> str:
        was_running = self.is_running
        self.is_running = False
        self.active_mic_label = "idle"
        self._stop_evt.set()
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return "🔇 Voice mode stopped." if was_running else "Voice mode was already off."

    def listen_once(self, *, max_seconds: float = 5.5) -> tuple[str, str]:
        """Record a single spoken utterance on demand (`/listen`), translate on GPU, and execute."""
        if not self.stt.ensure_loaded():
            return "", "❌ Local Whisper STT (`faster-whisper`) unavailable."

        stream, desc = open_mic_stream(self.config)
        if stream is None:
            return "", f"❌ {desc}"

        try:
            audio = self._capture_single_utterance(stream, max_seconds=max_seconds)
        finally:
            stream.close()

        if audio is None or audio.size < self.SAMPLE_RATE * 0.25:
            return "", f"🎙️ Didn't hear speech on {desc} — try speaking a bit closer to the mic."

        res = self.stt.transcribe_detailed(audio)
        if not res.text:
            return "", "🎙️ Could not understand audio."

        lang_tag = f"{res.detected_language.upper()}->{res.task}"
        addressed, cmd = extract_wake_command(
            res.text,
            robot_name=self.config.robot_name,
            require_wake_word=False,
        )
        if not addressed or not cmd:
            return res.text, f"🎙️ [{desc} | {lang_tag} {res.inference_ms:.0f}ms] Heard '{res.text}' — no command extracted."
        reply = self.on_command(cmd)
        self.speaker.speak(reply, blocking=False)
        return f"[{lang_tag} {res.inference_ms:.0f}ms] {res.text}", reply

    def handle_transcript(
        self,
        transcript: str,
        *,
        speech_result: SpeechResult | None = None,
        now: float | None = None,
    ) -> str | None:
        """Process a recognized/translated transcript using wake-word + 8s active follow-up window."""
        ts = time.monotonic() if now is None else now
        in_followup = ts < self._followup_until
        addressed, cmd = extract_wake_command(
            transcript,
            robot_name=self.config.robot_name,
            require_wake_word=self.config.voice_require_wake_word and not in_followup,
        )
        if not addressed:
            lang_tag = speech_result.detected_language.upper() if speech_result else "??"
            if len(transcript.strip()) >= 2:
                self.on_log(
                    f"[🎤 heard ({lang_tag}): \"{transcript}\" — say '{self.config.robot_name.title()}, ...' "
                    f"or start with --no-wake-word]"
                )
            return None

        self._followup_until = ts + 8.0
        meta = ""
        if speech_result is not None:
            lang = speech_result.detected_language.upper()
            arrow = "->EN" if (speech_result.task == "translate" and lang != "EN") else ""
            meta = f" | {lang}{arrow} {speech_result.inference_ms:.0f}ms"

        if not cmd:
            ack = f"Yes? {self.config.robot_name.title()} is listening!"
            self.on_log(f"[🤖 {self.config.robot_name.upper()}{meta}] {ack}")
            self.speaker.speak(ack, blocking=False)
            return ack

        self.on_log(f"[🎤 {self.active_mic_label}{meta}] {cmd}")
        reply = self.on_command(cmd)
        self.on_log(f"[🤖 {self.config.robot_name.upper()}] {reply}")
        self.speaker.speak(reply, blocking=False)
        return reply

    def _capture_single_utterance(self, stream: AudioChunkStream, *, max_seconds: float) -> np.ndarray | None:
        chunks: list[np.ndarray] = []
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=4)
        in_speech = False
        silent_chunks = 0
        max_chunks = int(max_seconds * 10)
        for _ in range(stream.warmup_chunks):
            stream.read_exact(self.CHUNK_BYTES)
        for _ in range(max_chunks):
            buf = stream.read_exact(self.CHUNK_BYTES)
            if not buf or len(buf) < self.CHUNK_BYTES:
                break
            pcm = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
            pcm = pcm - float(np.mean(pcm))
            rms = float(np.sqrt(np.mean(pcm * pcm)))
            if not in_speech:
                pre_roll.append(pcm)
                if rms >= self.config.voice_vad_threshold:
                    in_speech = True
                    chunks.extend(pre_roll)
                    silent_chunks = 0
            else:
                chunks.append(pcm)
                if rms < self.config.voice_vad_threshold * 0.75:
                    silent_chunks += 1
                    if silent_chunks >= 9:
                        break
                else:
                    silent_chunks = 0
        if not chunks:
            return None
        return np.concatenate(chunks)

    def _listen_loop(self, stream: AudioChunkStream) -> None:
        try:
            pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=5)
            utterance: list[np.ndarray] = []
            in_speech = False
            silent_chunks = 0
            warmup_chunks = stream.warmup_chunks
            noise_floor = 0.003

            while not self._stop_evt.is_set():
                buf = stream.read_exact(self.CHUNK_BYTES)
                if not buf or len(buf) < self.CHUNK_BYTES:
                    time.sleep(0.05)
                    continue

                if warmup_chunks > 0:
                    warmup_chunks -= 1
                    continue

                # Mute VAD while Dofbot is speaking (+350ms tail) to avoid self-triggering
                now = time.monotonic()
                if self.speaker.is_speaking or now < self.speaker.last_spoke_until:
                    pre_roll.clear()
                    utterance.clear()
                    in_speech = False
                    silent_chunks = 0
                    continue

                pcm = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
                pcm = pcm - float(np.mean(pcm))
                rms = float(np.sqrt(np.mean(pcm * pcm)))

                # Adaptive noise-floor VAD (handles quiet DMICs and noisier rooms automatically!)
                speech_thresh = max(self.config.voice_vad_threshold, min(0.045, noise_floor * 2.8))

                if not in_speech:
                    noise_floor = 0.90 * noise_floor + 0.10 * min(rms, 0.03)
                    pre_roll.append(pcm)
                    if rms >= speech_thresh:
                        in_speech = True
                        utterance = list(pre_roll)
                        silent_chunks = 0
                else:
                    utterance.append(pcm)
                    if rms < speech_thresh * 0.72:
                        silent_chunks += 1
                    else:
                        silent_chunks = 0

                    # Flush utterance after ~0.8s silence or 6.5s max length
                    if silent_chunks >= 8 or len(utterance) >= 65:
                        audio = np.concatenate(utterance)
                        utterance = []
                        in_speech = False
                        silent_chunks = 0
                        if audio.size >= int(self.SAMPLE_RATE * 0.30):
                            res = self.stt.transcribe_detailed(audio)
                            if res.text:
                                self.handle_transcript(res.text, speech_result=res)
        except Exception as e:
            if not self._stop_evt.is_set():
                self.on_log(f"[VOICE ERR] {e}")
        finally:
            self.is_running = False
            self.active_mic_label = "idle"
            stream.close()
            if self._stream is stream:
                self._stream = None
