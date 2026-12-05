"""
Voice Input (Mic + Wake-Word "Dofbot" + Whisper STT) & Speaker Output (TTS) for DofbotAgent.

Designed primarily for Agent Mode (`dofbot-agent --voice` / `/voice on`) and optionally
paired with Dog Mode (`dofbot-vision --dog --voice`):
- Mic Capture : PipeWire (`pw-record`) or ALSA (`arecord`) on host laptop (or optional SSH
                stream from DOFBOT camera USB mic `plughw:2,0` via `voice_mic_source="robot"`).
- VAD         : Pure-NumPy RMS voice-activity detection with pre-roll & echo-self-trigger lockout
                while Dofbot is speaking.
- STT         : Local `faster-whisper` (`tiny.en`, primed with custom "Dofbot" robotics vocabulary).
- Wake Name   : Responds to "Dofbot" (and common ASR phonetic variants like "dof bot", "doffbot",
                "duff bot", "dog bot") + opens an 8s follow-up conversation window.
- Speaker TTS : `edge-tts` neural voice (via `ffmpeg` + `pw-play`/`aplay`) with instant offline
                fallback to `spd-say` / `espeak-ng` / `espeak`.
"""
import asyncio
import collections
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dofbotagent.config import DofbotConfig

# Phonetic variants Whisper may output when hearing "Dofbot"
DEFAULT_WAKE_ALIASES: tuple[str, ...] = (
    "dofbot",
    "dof bot",
    "doffbot",
    "doff bot",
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
)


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

    # Match optional greeting ("hey", "hi", "ok", "okay", "hello", "yo") + wake alias
    escaped = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    pattern = re.compile(
        rf"(?:^|\b)(?:(?:hey|hi|hello|ok|okay|yo|good\s+boy|good\s+dog)\s+)?(?:{escaped})\b[\s,.:;!?-]*",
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
    # Replace verbose raw 6-DOF pose arrays with concise wording
    s = re.sub(r"\[\s*\d+(?:\s*,\s*\d+){5}\s*\]", "", s)
    # Remove markdown formatting & slash prefixes
    s = re.sub(r"[`*_#]+", "", s)
    # Remove non-ASCII symbols/emojis while preserving letters, numbers, and punctuation
    s = re.sub(r"[^\x20-\x7E\n]+", " ", s)
    # Collapse whitespace & keep first 2 sentences so spoken replies feel snappy
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > 220:
        parts = re.split(r"(?<=[.!?])\s+", s)
        s = " ".join(parts[:2])[:220].strip()
    return s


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
        # "auto": prefer natural edge-tts if installed + ffmpeg + player, else offline spd-say/espeak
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
    """Local speech-to-text engine (`faster-whisper`) primed with Dofbot's vocabulary."""

    INITIAL_PROMPT = (
        "Dofbot, hey Dofbot, dog mode, shake hands, give paw, inspect, hold this, "
        "drop it, wave, nod, home, look up, look down, find human, find cup, track, "
        "what do you see, describe the room, emergency stop."
    )

    def __init__(self, config: DofbotConfig):
        self.config = config
        self._model = None
        self.device: str = "uninitialized"

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            from faster_whisper import WhisperModel
        except Exception:
            return False

        # Try CUDA first if enabled, cleanly fall back to CPU int8 if cuBLAS/cuDNN mismatch
        attempts: list[tuple[str, str]] = (
            [("cuda", "float16"), ("cpu", "int8")] if self.config.use_gpu else [("cpu", "int8")]
        )
        for dev, ctype in attempts:
            try:
                self._model = WhisperModel(
                    self.config.voice_whisper_model,
                    device=dev,
                    compute_type=ctype,
                )
                self.device = f"{dev} ({ctype})"
                return True
            except Exception:
                self._model = None
        return False

    def transcribe(self, audio_f32_16k: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 audio array into text."""
        if audio_f32_16k.size < 1600:
            return ""
        if not self.ensure_loaded():
            return ""
        assert self._model is not None
        try:
            segments, _ = self._model.transcribe(
                audio_f32_16k,
                language="en",
                beam_size=1,
                vad_filter=True,
                initial_prompt=self.INITIAL_PROMPT,
            )
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        except Exception:
            return ""


class DofbotVoiceAssistant:
    """
    Full-duplex voice controller for Dofbot (Agent Mode & Dog Mode):
    - Listens continuously on mic (`pw-record` / `arecord` local or SSH robot USB camera mic)
    - Wakes on name "Dofbot" (with 8s active conversation window so follow-ups feel natural)
    - Routes spoken commands through `on_command(cmd_text) -> reply_text`
    - Speaks replies back via `DofbotSpeaker` while automatically muting mic VAD during playback.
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
        self._proc: subprocess.Popen | None = None
        self.is_running: bool = False
        self._followup_until: float = 0.0

    def _build_record_cmd(self) -> list[str] | None:
        if self.config.voice_mic_source.strip().lower() == "robot":
            # Stream from Jetson Nano's verified USB camera mic (ALSA card 2, device 0)
            if shutil.which("ssh"):
                return [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=4",
                    f"jetson@{self.config.host}",
                    "arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -t raw -q -",
                ]
        if shutil.which("pw-cat"):
            return [
                "pw-cat",
                "--record",
                "--raw",
                "--format=s16",
                "--rate=16000",
                "--channels=1",
                "-",
            ]
        if shutil.which("arecord"):
            return [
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
                "-",
            ]
        return None

    def start(self) -> tuple[bool, str]:
        if self.is_running:
            return True, f"🎙️ Voice mode already active (name='{self.config.robot_name}', speaker={self.speaker.backend})."

        rec_cmd = self._build_record_cmd()
        if rec_cmd is None:
            return False, "No microphone capture tool found (`pw-record` or `arecord`)."

        if not self.stt.ensure_loaded():
            return False, "Local Whisper STT (`faster-whisper`) not installed. Install with `pip install faster-whisper`."

        self._stop_evt.clear()
        self.is_running = True
        self._thread = threading.Thread(
            target=self._listen_loop,
            args=(rec_cmd,),
            name="dofbot-voice-listener",
            daemon=True,
        )
        self._thread.start()
        wake_note = (
            f"Say '{self.config.robot_name.title()}, <command>'"
            if self.config.voice_require_wake_word
            else "Listening for any command"
        )
        self.speaker.speak(f"Hi, I am {self.config.robot_name.title()}. Ready to listen!", blocking=False)
        return (
            True,
            f"🎙️ Voice Mode STARTED (mic={self.config.voice_mic_source}, STT={self.config.voice_whisper_model}@{self.stt.device}, "
            f"speaker={self.speaker.backend}). {wake_note}.",
        )

    def stop(self) -> str:
        was_running = self.is_running
        self.is_running = False
        self._stop_evt.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return "🔇 Voice mode stopped." if was_running else "Voice mode was already off."

    def listen_once(self, *, max_seconds: float = 5.5) -> tuple[str, str]:
        """Record a single spoken command on demand (`/listen`) and execute it."""
        rec_cmd = self._build_record_cmd()
        if rec_cmd is None:
            return "", "❌ No microphone capture tool found (`pw-record` or `arecord`)."
        if not self.stt.ensure_loaded():
            return "", "❌ Local Whisper STT (`faster-whisper`) unavailable."

        audio = self._capture_single_utterance(rec_cmd, max_seconds=max_seconds)
        if audio is None or audio.size < self.SAMPLE_RATE * 0.25:
            return "", "🎙️ Didn't hear speech — try speaking a bit closer to the mic."
        transcript = self.stt.transcribe(audio)
        if not transcript:
            return "", "🎙️ Could not understand audio."
        addressed, cmd = extract_wake_command(
            transcript,
            robot_name=self.config.robot_name,
            require_wake_word=False,
        )
        if not addressed or not cmd:
            return transcript, f"🎙️ Heard '{transcript}' — no command extracted."
        reply = self.on_command(cmd)
        self.speaker.speak(reply, blocking=False)
        return transcript, reply

    def handle_transcript(self, transcript: str, *, now: float | None = None) -> str | None:
        """Process a recognized transcript using wake-word + 8s active follow-up window."""
        ts = time.monotonic() if now is None else now
        in_followup = ts < self._followup_until
        addressed, cmd = extract_wake_command(
            transcript,
            robot_name=self.config.robot_name,
            require_wake_word=self.config.voice_require_wake_word and not in_followup,
        )
        if not addressed:
            return None

        # Open/extend follow-up conversation window so next sentence doesn't need wake word
        self._followup_until = ts + 8.0
        if not cmd:
            ack = f"Yes? {self.config.robot_name.title()} is listening!"
            self.on_log(f"[🤖 {self.config.robot_name.upper()}] {ack}")
            self.speaker.speak(ack, blocking=False)
            return ack

        self.on_log(f"[🎤 YOU -> {self.config.robot_name.upper()}] {cmd}")
        reply = self.on_command(cmd)
        self.on_log(f"[🤖 {self.config.robot_name.upper()}] {reply}")
        self.speaker.speak(reply, blocking=False)
        return reply

    def _capture_single_utterance(self, rec_cmd: list[str], *, max_seconds: float) -> np.ndarray | None:
        proc = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            chunks: list[np.ndarray] = []
            pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=4)
            in_speech = False
            silent_chunks = 0
            max_chunks = int(max_seconds * 10)
            assert proc.stdout is not None
            # Discard brief DMIC startup DC-offset transient (~0.6s)
            for _ in range(6):
                proc.stdout.read(self.CHUNK_BYTES)
            for _ in range(max_chunks):
                buf = proc.stdout.read(self.CHUNK_BYTES)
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
                        if silent_chunks >= 9:  # ~0.9s silence ends utterance
                            break
                    else:
                        silent_chunks = 0
            if not chunks:
                return None
            return np.concatenate(chunks)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def _listen_loop(self, rec_cmd: list[str]) -> None:
        try:
            proc = subprocess.Popen(rec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._proc = proc
            assert proc.stdout is not None

            pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=4)
            utterance: list[np.ndarray] = []
            in_speech = False
            silent_chunks = 0
            warmup_chunks = 10  # skip ~1.0s DMIC startup DC transient

            while not self._stop_evt.is_set():
                buf = proc.stdout.read(self.CHUNK_BYTES)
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

                if not in_speech:
                    pre_roll.append(pcm)
                    if rms >= self.config.voice_vad_threshold:
                        in_speech = True
                        utterance = list(pre_roll)
                        silent_chunks = 0
                else:
                    utterance.append(pcm)
                    if rms < self.config.voice_vad_threshold * 0.75:
                        silent_chunks += 1
                    else:
                        silent_chunks = 0

                    # Flush utterance after ~0.85s silence or 6.5s max length
                    if silent_chunks >= 9 or len(utterance) >= 65:
                        audio = np.concatenate(utterance)
                        utterance = []
                        in_speech = False
                        silent_chunks = 0
                        if audio.size >= int(self.SAMPLE_RATE * 0.35):
                            text = self.stt.transcribe(audio)
                            if text:
                                self.handle_transcript(text)
        except Exception as e:
            if not self._stop_evt.is_set():
                self.on_log(f"[VOICE ERR] {e}")
        finally:
            self.is_running = False
            if self._proc is not None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
                self._proc = None
