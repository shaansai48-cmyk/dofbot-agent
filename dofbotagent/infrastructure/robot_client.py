"""
Yahboom DOFBOT Hardware Transport Layer (HTTP /init + TCP Port 6000) & Dry-Run Simulator.
"""
from abc import ABC, abstractmethod
import socket
import threading
import time
from typing import Optional
import requests

from dofbotagent.config import DofbotConfig
from dofbotagent.domain.protocol import (
    decode_read_all,
    encode_home,
    encode_read_all,
    encode_servo,
    encode_servo6,
)


class DofbotTransport(ABC):
    """Transport interface for sending Yahboom TCP protocol frames."""

    @abstractmethod
    def connect(self) -> bool:
        """Initialize and connect to the DOFBOT TCP server."""

    @abstractmethod
    def close(self) -> None:
        """Close underlying transport."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if transport is currently ready."""

    @abstractmethod
    def send_frame(self, frame: str, expect_reply: bool = False, timeout_s: float = 1.5) -> str:
        """Send a raw `$...#` Yahboom command frame and optionally return reply text."""

    @abstractmethod
    def read_pose(self) -> Optional[list[int]]:
        """Read current 6-DOF servo angles."""


class YahboomTCPClient(DofbotTransport):
    """
    Live network client for Yahboom DOFBOT running `APP_DOFBOT/YahboomArm.py`.
    Automatically calls `GET http://<host>:6500/init` to ensure TCP port 6000 is listening,
    connects to `<host>:6000`, consumes the `$0102100d#` handshake banner, and sends commands.
    """

    def __init__(self, config: DofbotConfig):
        self.config = config
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._connected = False
        self.last_error: str = ""

    def _trigger_http_init(self) -> None:
        try:
            requests.get(self.config.init_url, timeout=self.config.connect_timeout_s)
        except Exception as e:
            self.last_error = f"HTTP /init failed ({self.config.init_url}): {e}"

    def connect(self) -> bool:
        with self._lock:
            self._close_unlocked()
            # Ensure TCP:6000 server thread is booted on the Jetson via /init
            self._trigger_http_init()
            time.sleep(0.15)
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(self.config.connect_timeout_s)
                sock.connect((self.config.host, self.config.tcp_port))
                # Consume initial `$0102100d#` greeting frame sent by YahboomArm.py
                sock.settimeout(1.2)
                banner = b""
                try:
                    banner = sock.recv(1024)
                except socket.timeout:
                    print(
                        "[WARN] Connected to DOFBOT TCP:6000, but no handshake banner arrived — "
                        "close any other client (e.g., YahboomRobot iOS app or another dofbot-agent)."
                    )
                sock.settimeout(self.config.connect_timeout_s)
                self._sock = sock
                self._connected = True
                self.last_error = "" if banner else "No TCP handshake banner (another client may hold port 6000)"
                return True
            except Exception as e:
                self.last_error = f"TCP connect {self.config.host}:{self.config.tcp_port} failed: {e}"
                self._connected = False
                return False

    def _close_unlocked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._connected = False

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def is_connected(self) -> bool:
        return self._connected and self._sock is not None

    def send_frame(self, frame: str, expect_reply: bool = False, timeout_s: float = 1.5) -> str:
        if not self.is_connected():
            if not self.connect():
                raise ConnectionError(self.last_error or "Unable to connect to DOFBOT")

        with self._lock:
            assert self._sock is not None
            try:
                self._sock.sendall(frame.encode("utf-8"))
                if not expect_reply:
                    return ""
                prev_timeout = self._sock.gettimeout()
                self._sock.settimeout(timeout_s)
                try:
                    data = self._sock.recv(1024).decode("utf-8", errors="ignore")
                    return data
                except socket.timeout:
                    return ""
                finally:
                    self._sock.settimeout(prev_timeout)
            except Exception as e:
                self._close_unlocked()
                self.last_error = f"TCP send error: {e}"
                raise ConnectionError(self.last_error) from e

    def read_pose(self) -> Optional[list[int]]:
        reply = self.send_frame(encode_read_all(), expect_reply=True, timeout_s=2.0)
        return decode_read_all(reply)


class SimulatedDofbotClient(DofbotTransport):
    """
    In-memory 6-DOF Yahboom DOFBOT simulator for offline tests, dry-run validation,
    and verifying protocol framing without physically moving the robot arm.
    """

    def __init__(self, initial_pose: Optional[list[int]] = None):
        self.pose: list[int] = list(initial_pose) if initial_pose else [90, 135, 20, 25, 90, 30]
        self.torque_enabled: bool = True
        self.rgb_code: int = 0
        self.mode: str = "Standard"
        self.history: list[str] = []
        self._connected: bool = False
        self._lock = threading.Lock()

    def connect(self) -> bool:
        self._connected = True
        return True

    def close(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def send_frame(self, frame: str, expect_reply: bool = False, timeout_s: float = 1.5) -> str:
        with self._lock:
            if not self._connected:
                self._connected = True
            self.history.append(frame)
            if not (frame.startswith("$") and frame.endswith("#") and len(frame) >= 5):
                return ""
            cmd = frame[1:3]
            if cmd == "01":
                return "$0102100d#"
            if cmd == "03":
                body = "".join(f"{a:03d}" for a in self.pose)
                chk = (3 + 20 + 6 + sum(self.pose)) & 0xFF
                return f"$032006{body}{chk:02x}#"
            if cmd == "04" and len(frame) >= 11:
                sid = int(frame[5:7])
                ang = int(frame[7:10])
                if 1 <= sid <= 6 and self.torque_enabled:
                    self.pose[sid - 1] = ang
            elif cmd == "05" and len(frame) >= 30:
                if self.torque_enabled:
                    self.pose = [int(frame[7 + i * 3 : 10 + i * 3]) for i in range(6)]
            elif cmd == "07":
                if self.torque_enabled:
                    self.pose = [90, 90, 90, 90, 90, 180]
            elif cmd == "09" and len(frame) >= 7:
                self.torque_enabled = frame[5] == "1"
            elif cmd == "0C" and len(frame) >= 8:
                self.rgb_code = int(frame[5:7])
            elif cmd == "0F" and len(frame) >= 7:
                self.mode = "facefunction" if frame[5] == "1" else "Standard"
            elif cmd == "00" and len(frame) >= 8:
                page = int(frame[5:7])
                if page == 0:
                    self.mode = "Standard"
                    self.rgb_code = 0
                elif page == 4 and self.torque_enabled:
                    self.pose = [90, 135, 20, 25, 90, 30]
            return ""

    def read_pose(self) -> Optional[list[int]]:
        reply = self.send_frame(encode_read_all(), expect_reply=True)
        return decode_read_all(reply)
