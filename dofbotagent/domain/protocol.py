"""
Byte-exact Yahboom DOFBOT TCP Port 6000 Protocol Encoder & Decoder.
Verified directly against `/home/jetson/APP_DOFBOT/YahboomArm.py` on DOFBOT Nano B01 SUB.

Frame format:
    $<CMD:2hex><LEN:2dec><PAYLOAD><CHECKSUM:2hex>#
"""
import re
from typing import Optional

RGB_COLOR_CODES: dict[str, int] = {
    "off": 0,
    "red": 1,
    "green": 2,
    "blue": 3,
    "yellow": 4,
}

PAGE_CODES: dict[str, int] = {
    "standard": 0,
    "action_group": 1,
    "gesture": 2,
    "color_interaction": 3,
    "tracking": 4,
    "garbage": 5,
}

COLOR_TRACK_CODES: dict[str, int] = {
    "off": 0,
    "red": 1,
    "green": 2,
    "blue": 3,
    "yellow": 4,
}


def _checksum_hex(cmd_hex: str, length_val: int, *numeric_fields: int) -> str:
    total = int(cmd_hex, 16) + length_val + sum(numeric_fields)
    return f"{total & 0xFF:02x}"


def encode_page(page_name: str) -> str:
    code = PAGE_CODES[page_name.lower()]
    chk = _checksum_hex("00", 4, code)
    return f"$0004{code:02d}{chk}#"


def encode_version() -> str:
    return "$01020003#"


def encode_read_servo(servo_id: int) -> str:
    chk = _checksum_hex("02", 4, servo_id)
    return f"$0204{servo_id:02d}{chk}#"


def encode_read_all() -> str:
    """Request all 6 servo angles (`cmd 03`)."""
    chk = _checksum_hex("03", 4, 6)
    return f"$030406{chk}#"


def decode_read_all(raw: str) -> Optional[list[int]]:
    """
    Parse `$032006AAA BBB CCC DDD EEE FFF CC#` (without spaces) returned by YahboomArm.py.
    """
    m = re.search(r"\$0320(\d{2})(\d{18})[0-9a-fA-F]{2}#", raw)
    if not m:
        return None
    payload = m.group(2)
    return [int(payload[i : i + 3]) for i in range(0, 18, 3)]


def encode_servo(servo_id: int, angle: int) -> str:
    """Move a single servo (`cmd 04`, 500ms default in YahboomArm.py)."""
    chk = _checksum_hex("04", 7, servo_id, angle)
    return f"$0407{servo_id:02d}{angle:03d}{chk}#"


def encode_servo6(angles: list[int], duration_ms: int = 800) -> str:
    """Move all 6 servos simultaneously with duration (`cmd 05`)."""
    if len(angles) != 6:
        raise ValueError(f"Expected 6 angles, got {len(angles)}")
    ms = max(50, min(9999, int(duration_ms)))
    a = [int(round(v)) for v in angles]
    chk = _checksum_hex("05", 24, 6, *a, ms)
    body = "".join(f"{v:03d}" for v in a)
    return f"$052406{body}{ms:04d}{chk}#"


def encode_home() -> str:
    """Return to Yahboom factory center pose `[90,90,90,90,90,180]` (`cmd 07`)."""
    return "$07020009#"


def encode_action_group(group_index: int) -> str:
    """Trigger pre-created custom action group (`0` stops active group) (`cmd 08`)."""
    idx = max(0, min(20, int(group_index)))
    chk = _checksum_hex("08", 4, idx)
    return f"$0804{idx:02d}{chk}#"


def encode_torque(enabled: bool) -> str:
    """Emergency stop (`enabled=False` -> torque off) or restore torque (`enabled=True`) (`cmd 09`)."""
    state = 1 if enabled else 0
    chk = _checksum_hex("09", 3, state)
    return f"$0903{state}{chk}#"


def encode_calibrate_mid(servo_id: Optional[int] = None) -> str:
    """Set midpoint calibration offset (`servo_id=None` -> all `'ff'`) (`cmd 0A`)."""
    if servo_id is None:
        return "$0A04ff0d#"
    chk = _checksum_hex("0A", 4, servo_id)
    return f"$0A04{servo_id:02d}{chk}#"


def encode_rgb(color: str) -> str:
    """Set expansion board RGB LED (`off|red|green|blue|yellow`) (`cmd 0C`)."""
    code = RGB_COLOR_CODES[color.lower()]
    chk = _checksum_hex("0C", 4, code)
    return f"$0C04{code:02d}{chk}#"


def encode_scenario(scenario: str, enabled: bool = True) -> str:
    """
    Encode built-in Yahboom scenario commands (`00`, `0F`, `10`, `12`, `16`, `17`).
    """
    name = scenario.lower().strip()
    sw = 1 if enabled else 0

    if name in ("standard", "stop", "idle"):
        return encode_page("standard")
    if name in ("face_follow", "face"):
        chk = _checksum_hex("0F", 5, sw)
        return f"$0F05{sw}{chk}#"
    if name.startswith("color_track_"):
        color = name.replace("color_track_", "")
        code = COLOR_TRACK_CODES[color] if enabled else 0
        chk = _checksum_hex("10", 4, code)
        return f"$1004{code:02d}{chk}#"
    if name == "gesture_action":
        chk = _checksum_hex("16", 4, 1, sw)
        return f"$16041{sw}{chk}#"
    if name == "gesture_stack":
        chk = _checksum_hex("16", 4, 2, sw)
        return f"$16042{sw}{chk}#"
    if name in ("youput_wecatch", "color_sorting_hand"):
        chk = _checksum_hex("17", 4, 1, sw)
        return f"$17041{sw}{chk}#"
    if name in ("snake", "snake_follow"):
        chk = _checksum_hex("17", 4, 2, sw)
        return f"$17042{sw}{chk}#"
    if name in ("garbage", "rubbish"):
        mode = 1 if enabled else 4
        chk = _checksum_hex("12", 4, mode)
        return f"$1204{mode:02d}{chk}#"
    raise ValueError(
        f"Unsupported scenario '{scenario}'. Valid: standard, face_follow, "
        f"color_track_red|green|blue|yellow, gesture_action, gesture_stack, snake, garbage"
    )
