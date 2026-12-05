"""
Resilient MJPEG Camera Stream Client for Yahboom DOFBOT (`http://<host>:6500/video_feed`).
Parses raw multipart JPEG boundaries (`0xFFD8`..`0xFFD9`) over HTTP streaming in a background
daemon thread so local facial recognition always gets the freshest frame with zero buffer lag.
Also supports local webcam indices (e.g. `0`) or video file paths for testing.
"""
import threading
import time
from typing import Optional, Union
import cv2
import numpy as np
import requests


class RobotCameraStream:
    """
    Background frame grabber supporting:
    - HTTP MJPEG stream from DOFBOT (`http://192.168.50.76:6500/video_feed`)
    - Local OpenCV VideoCapture source (webcam index `0` or video path)
    """

    def __init__(
        self,
        source: Union[str, int],
        connect_timeout_s: float = 4.0,
        read_timeout_s: float = 5.0,
    ):
        self.source = source
        self.connect_timeout_s = connect_timeout_s
        self.read_timeout_s = read_timeout_s

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_count: int = 0
        self._fps: float = 0.0
        self._connected: bool = False
        self._last_error: str = ""
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="dofbot-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def fps(self) -> float:
        return round(self._fps, 1)

    @property
    def last_error(self) -> str:
        return self._last_error

    def get_latest_frame(self, max_age_s: float = 3.0) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_frame is None:
                return None
            if (time.monotonic() - self._latest_ts) > max_age_s:
                return None
            return self._latest_frame.copy()

    def grab_single_frame(self, timeout_s: float = 4.0) -> Optional[np.ndarray]:
        """Convenience method to grab one frame, starting the stream briefly if needed."""
        started_here = False
        if self._thread is None or not self._thread.is_alive():
            self.start()
            started_here = True
        deadline = time.monotonic() + timeout_s
        try:
            while time.monotonic() < deadline:
                frame = self.get_latest_frame(max_age_s=2.0)
                if frame is not None:
                    return frame
                time.sleep(0.05)
            return None
        finally:
            if started_here:
                self.stop()

    def _publish_frame(self, frame: np.ndarray, fps_window_start: float, fps_frames: int) -> tuple[float, int]:
        now = time.monotonic()
        fps_frames += 1
        elapsed = now - fps_window_start
        with self._lock:
            self._latest_frame = frame
            self._latest_ts = now
            self._frame_count += 1
            self._connected = True
            self._last_error = ""
            if elapsed >= 1.0:
                self._fps = fps_frames / elapsed
                fps_window_start = now
                fps_frames = 0
        return fps_window_start, fps_frames

    def _run_loop(self) -> None:
        is_http = isinstance(self.source, str) and self.source.startswith(("http://", "https://"))
        while not self._stop_event.is_set():
            try:
                if is_http:
                    self._stream_http_mjpeg(str(self.source))
                else:
                    self._stream_opencv_capture(self.source)
            except Exception as e:
                self._connected = False
                self._last_error = str(e)
            if not self._stop_event.is_set():
                time.sleep(1.0)

    def _stream_http_mjpeg(self, url: str) -> None:
        with requests.get(
            url,
            stream=True,
            timeout=(self.connect_timeout_s, self.read_timeout_s),
        ) as resp:
            resp.raise_for_status()
            buf = bytearray()
            fps_start = time.monotonic()
            fps_frames = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if self._stop_event.is_set():
                    return
                if not chunk:
                    continue
                buf.extend(chunk)
                # Prevent unbounded memory growth on malformed stream
                if len(buf) > 4 * 1024 * 1024:
                    del buf[:-65536]
                while True:
                    soi = buf.find(b"\xff\xd8")
                    if soi == -1:
                        break
                    eoi = buf.find(b"\xff\xd9", soi + 2)
                    if eoi == -1:
                        if soi > 0:
                            del buf[:soi]
                        break
                    jpg_bytes = bytes(buf[soi : eoi + 2])
                    del buf[: eoi + 2]
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        fps_start, fps_frames = self._publish_frame(frame, fps_start, fps_frames)

    def _stream_opencv_capture(self, source: Union[str, int]) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        fps_start = time.monotonic()
        fps_frames = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Video source read ended: {source}")
                fps_start, fps_frames = self._publish_frame(frame, fps_start, fps_frames)
                time.sleep(0.005)
        finally:
            cap.release()
            self._connected = False
