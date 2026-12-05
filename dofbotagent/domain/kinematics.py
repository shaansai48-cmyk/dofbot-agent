"""
Visual Servoing PID Controller & Autonomous Human Search Sweep for DOFBOT 6-DOF Arm.
Geometry verified against Yahboom's `dofbot_face_follow/scripts/face_follow.py`:
- Horizontal pan: Servo 1 (`0..180`, higher = left, lower = right)
- Vertical tilt:  Servos 3 & 4 share pitch (`s3 + s4`, higher = pitch UP toward sofa/standing)
- Shoulder lift:  Servo 2 (`95..135`, lower = raises arm higher to look upward)
"""
from dataclasses import dataclass

from dofbotagent.config import DofbotConfig


@dataclass
class PIDState:
    integral: float = 0.0
    prev_error: float = 0.0


# Multi-elevation room sweep waypoints `[s1, s2, s3, s4, s5, s6]`
# Prioritizes sofa/chair/standing heights first, then mid-level and high-standing.
HUMAN_SEARCH_WAYPOINTS: list[list[int]] = [
    # Row 1: Sofa / chair seated height (tilted upward)
    [90, 115, 45, 60, 90, 30],
    [125, 115, 45, 60, 90, 30],
    [155, 115, 45, 60, 90, 30],
    [55, 115, 45, 60, 90, 30],
    [25, 115, 45, 60, 90, 30],
    # Row 2: Standing / high elevation
    [35, 100, 60, 75, 90, 30],
    [90, 100, 60, 75, 90, 30],
    [145, 100, 60, 75, 90, 30],
    # Row 3: Desk / forward level
    [140, 125, 25, 45, 90, 30],
    [90, 125, 25, 45, 90, 30],
    [40, 125, 25, 45, 90, 30],
]


class VisualServoPID:
    """
    Smooth, deadband-filtered, slew-rate-limited PID controller converting
    2D target pixel error `(W/2 - cx, H/2 - cy)` into safe 6-DOF joint targets,
    plus manual pan/tilt nudges and multi-elevation human-search sweep.
    """

    def __init__(self, config: DofbotConfig):
        self.config = config
        self.pan_deg: float = 90.0
        self.shoulder_deg: int = 120
        self.tilt_total_deg: float = 85.0  # split across servo 3 & servo 4
        self.wrist_roll_deg: int = 90
        self.gripper_deg: int = 30
        self._pid_x = PIDState()
        self._pid_y = PIDState()
        self._search_idx: int = 0

    def reset(self, pose: list[int] | None = None) -> list[int]:
        self._pid_x = PIDState()
        self._pid_y = PIDState()
        if pose and len(pose) == 6:
            self.pan_deg = float(pose[0])
            self.shoulder_deg = int(pose[1])
            self.tilt_total_deg = float(pose[2] + pose[3])
            self.wrist_roll_deg = int(pose[4])
            self.gripper_deg = int(pose[5])
        else:
            self.pan_deg = 90.0
            self.shoulder_deg = 120
            self.tilt_total_deg = 85.0
            self.wrist_roll_deg = 90
            self.gripper_deg = 30
        return self.current_joints()

    def current_joints(self) -> list[int]:
        s3 = int(round(max(0.0, min(160.0, self.tilt_total_deg * 0.45))))
        s4 = int(round(max(0.0, min(170.0, self.tilt_total_deg * 0.55))))
        return [
            int(round(max(10.0, min(170.0, self.pan_deg)))),
            int(max(85, min(145, self.shoulder_deg))),
            s3,
            s4,
            self.wrist_roll_deg,
            self.gripper_deg,
        ]

    def nudge(self, delta_pan: float = 0.0, delta_tilt: float = 0.0) -> list[int]:
        """Manual relative pan/tilt nudge (used by GUI arrows / keyboard controls)."""
        self.pan_deg = max(10.0, min(170.0, self.pan_deg + delta_pan))
        new_tilt = self.tilt_total_deg + delta_tilt
        # When tilting higher than 140°, automatically lift shoulder slightly so arm looks up cleanly
        if new_tilt > 140.0 and self.shoulder_deg > 100:
            self.shoulder_deg = max(95, self.shoulder_deg - int((new_tilt - 140.0) * 0.35))
        elif new_tilt < 70.0 and self.shoulder_deg < 130:
            self.shoulder_deg = min(135, self.shoulder_deg + int((70.0 - new_tilt) * 0.25))
        self.tilt_total_deg = max(10.0, min(260.0, new_tilt))
        self._pid_x = PIDState()
        self._pid_y = PIDState()
        return self.current_joints()

    def next_search_waypoint(self) -> list[int]:
        """Advance to the next multi-elevation room-scan waypoint to locate a human."""
        wp = list(HUMAN_SEARCH_WAYPOINTS[self._search_idx % len(HUMAN_SEARCH_WAYPOINTS)])
        self._search_idx = (self._search_idx + 1) % len(HUMAN_SEARCH_WAYPOINTS)
        self.reset(wp)
        return wp

    def reset_search(self) -> None:
        self._search_idx = 0

    def update(
        self,
        target_cx: float,
        target_cy: float,
        frame_w: int = 640,
        frame_h: int = 480,
    ) -> tuple[list[int], bool, float, float]:
        """
        Compute updated 6-DOF joint angles from detected target center `(target_cx, target_cy)`.
        Returns `(joints, moved, err_x, err_y)`.
        """
        err_x = (frame_w / 2.0) - target_cx  # positive when target is left of center -> increase pan
        err_y = (frame_h / 2.0) - target_cy  # positive when target is above center -> pitch UP

        moved = False
        max_step = self.config.max_tracking_step_deg

        if abs(err_x) > self.config.deadband_px:
            self._pid_x.integral = max(-300.0, min(300.0, self._pid_x.integral + err_x))
            deriv_x = err_x - self._pid_x.prev_error
            self._pid_x.prev_error = err_x
            delta_x = (
                self.config.pid_kp_x * err_x
                + self.config.pid_ki_x * self._pid_x.integral
                + self.config.pid_kd_x * deriv_x
            )
            delta_x = max(-max_step, min(max_step, delta_x))
            new_pan = max(10.0, min(170.0, self.pan_deg + delta_x))
            if abs(new_pan - self.pan_deg) >= 1.0:
                self.pan_deg = new_pan
                moved = True

        if abs(err_y) > self.config.deadband_px:
            self._pid_y.integral = max(-300.0, min(300.0, self._pid_y.integral + err_y))
            deriv_y = err_y - self._pid_y.prev_error
            self._pid_y.prev_error = err_y
            delta_y = (
                self.config.pid_kp_y * err_y
                + self.config.pid_ki_y * self._pid_y.integral
                + self.config.pid_kd_y * deriv_y
            )
            delta_y = max(-max_step * 1.5, min(max_step * 1.5, delta_y))
            new_tilt = max(10.0, min(260.0, self.tilt_total_deg + delta_y))
            # Assist high upward gaze with shoulder lift when tilt nears upper range
            if new_tilt > 140.0 and delta_y > 0 and self.shoulder_deg > 95:
                self.shoulder_deg = max(95, self.shoulder_deg - 2)
                moved = True
            elif new_tilt < 65.0 and delta_y < 0 and self.shoulder_deg < 130:
                self.shoulder_deg = min(130, self.shoulder_deg + 2)
                moved = True
            if abs(new_tilt - self.tilt_total_deg) >= 1.5:
                self.tilt_total_deg = new_tilt
                moved = True

        return self.current_joints(), moved, round(err_x, 1), round(err_y, 1)
