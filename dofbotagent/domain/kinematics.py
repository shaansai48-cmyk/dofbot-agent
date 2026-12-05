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


# Smooth serpentine multi-elevation room sweep waypoints `[s1, s2, s3, s4, s5, s6]`
# Uses gentle ~30° pan increments (never abrupt 100° jumps!) across seated, standing & desk heights.
HUMAN_SEARCH_WAYPOINTS: list[list[int]] = [
    # Row 1: Sofa / chair seated height (tilted slightly upward, smooth left->right sweep)
    [90, 114, 45, 60, 90, 30],
    [120, 114, 45, 60, 90, 30],
    [148, 114, 45, 60, 90, 30],
    [120, 114, 45, 60, 90, 30],
    [90, 114, 45, 60, 90, 30],
    [60, 114, 45, 60, 90, 30],
    [32, 114, 45, 60, 90, 30],
    # Row 2: Standing / high elevation (smooth right->left sweep)
    [45, 102, 58, 72, 90, 30],
    [90, 102, 58, 72, 90, 30],
    [135, 102, 58, 72, 90, 30],
    # Row 3: Desk / forward level (smooth left->right sweep)
    [125, 124, 28, 46, 90, 30],
    [90, 124, 28, 46, 90, 30],
    [55, 124, 28, 46, 90, 30],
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
            int(max(60, min(145, self.shoulder_deg))),
            s3,
            s4,
            self.wrist_roll_deg,
            self.gripper_deg,
        ]

    def nudge(self, delta_pan: float = 0.0, delta_tilt: float = 0.0) -> list[int]:
        """Manual relative pan/tilt nudge (supports deep downward look past 90°)."""
        self.pan_deg = max(10.0, min(170.0, self.pan_deg + delta_pan))
        new_tilt = self.tilt_total_deg + delta_tilt
        # Assist deep downward look by leaning shoulder S2 gently forward when s3+s4 gets low
        if new_tilt < 45.0 and delta_tilt < 0 and self.shoulder_deg > 66:
            self.shoulder_deg = max(66, self.shoulder_deg - int(max(3.0, abs(delta_tilt) * 0.45)))
        elif new_tilt > 70.0 and delta_tilt > 0 and self.shoulder_deg < 118:
            self.shoulder_deg = min(118, self.shoulder_deg + int(max(2.0, delta_tilt * 0.3)))
        self.tilt_total_deg = max(0.0, min(260.0, new_tilt))
        self._pid_x = PIDState()
        self._pid_y = PIDState()
        return self.current_joints()

    def next_search_waypoint(self) -> list[int]:
        """Advance to the next smooth multi-elevation room-scan waypoint to locate a target."""
        wp = list(HUMAN_SEARCH_WAYPOINTS[self._search_idx % len(HUMAN_SEARCH_WAYPOINTS)])
        self._search_idx = (self._search_idx + 1) % len(HUMAN_SEARCH_WAYPOINTS)
        self.reset(wp)
        return wp

    def next_search_waypoint_with_duration(self, current_pose: list[int] | None = None) -> tuple[list[int], int]:
        """Return `(waypoint, smooth_duration_ms)` scaled dynamically to angular travel distance."""
        prev = list(current_pose) if (current_pose and len(current_pose) == 6) else self.current_joints()
        wp = self.next_search_waypoint()
        max_delta = max(abs(wp[i] - prev[i]) for i in range(6))
        duration_ms = int(max(650, min(1400, 480 + max_delta * 14)))
        return wp, duration_ms

    def align_search_to_pan(self, pan_deg: float) -> None:
        """Pick the search waypoint nearest to current pan so resuming search never snaps backward."""
        best_idx = min(
            range(len(HUMAN_SEARCH_WAYPOINTS)),
            key=lambda i: abs(HUMAN_SEARCH_WAYPOINTS[i][0] - pan_deg),
        )
        self._search_idx = (best_idx + 1) % len(HUMAN_SEARCH_WAYPOINTS)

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
