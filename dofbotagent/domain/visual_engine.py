"""
Dynamic Visual-Servoing Calculation API (`dofbotagent.domain.visual_engine`).

Converts raw image-recognition detections (faces, human skeletons, COCO objects, or
salient room motion) into smooth, latency-compensated 6-DOF DOFBOT joint commands.

Key stabilization algorithms that eliminate face-tracking oscillation & hunting:
1. Adaptive EMA low-pass filtering on `(cx, cy, w, h)` to reject frame-to-frame detector jitter.
2. Per-axis hysteresis lock (Schmitt trigger: enter-lock at <= 32 px, stay locked until >= 60 px).
3. Optical FOV-to-angle mapping (`hfov=58°`, `vfov=44°`) with bounding-box distance-adaptive damping.
4. Move-settle latency window (`duration_ms + camera_latency_s`) so stale MJPEG frames captured
   mid-motion never trigger overshoot double-steps.
5. Velocity-aware target handoff & continuation glance when transitioning out of Find/Search mode.
"""
import math
import time
from typing import Literal

from pydantic import BaseModel, Field

from dofbotagent.config import DofbotConfig
from dofbotagent.domain.models import VisionState


class VisualTargetObservation(BaseModel):
    """Normalized image-recognition observation passed into the Dynamic Visual Calculation API."""

    kind: Literal["face", "human", "object", "motion"] = "face"
    label: str = "target"
    cx: float = Field(..., description="Target center X in pixels")
    cy: float = Field(..., description="Target center Y in pixels")
    w: float = Field(default=80.0, ge=1.0, description="Bounding box width in pixels")
    h: float = Field(default=80.0, ge=1.0, description="Bounding box height in pixels")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    frame_width: int = Field(default=640, ge=32)
    frame_height: int = Field(default=480, ge=32)
    timestamp_s: float | None = Field(default=None, description="Optional monotonic timestamp (s)")
    is_known: bool = False
    is_waving: bool = False

    @classmethod
    def from_vision_state(
        cls,
        vstate: VisionState,
        *,
        allow_human: bool = True,
        allow_object: bool = True,
        preferred_object_label: str | None = None,
        timestamp_s: float | None = None,
    ) -> "VisualTargetObservation | None":
        """Extract the highest-priority target observation from L1 `VisionState`."""
        if not vstate.stream_connected:
            return None

        # Explicit object search (e.g. `/find cup`) prioritizes matching recognized object
        if preferred_object_label and allow_object:
            wanted = preferred_object_label.strip().lower()
            matched = [o for o in vstate.objects if wanted in o.label.lower()]
            if matched:
                best = max(matched, key=lambda o: o.confidence * (o.w * o.h) ** 0.25)
                return cls(
                    kind="motion" if best.source == "motion" else "object",
                    label=best.label,
                    cx=best.cx,
                    cy=best.cy,
                    w=float(max(1, best.w)),
                    h=float(max(1, best.h)),
                    confidence=best.confidence,
                    frame_width=vstate.frame_width,
                    frame_height=vstate.frame_height,
                    timestamp_s=timestamp_s,
                )

        if vstate.target_face is not None:
            f = vstate.target_face
            return cls(
                kind="face",
                label=f.identity,
                cx=f.cx,
                cy=f.cy,
                w=float(max(1, f.w)),
                h=float(max(1, f.h)),
                confidence=f.confidence,
                frame_width=vstate.frame_width,
                frame_height=vstate.frame_height,
                timestamp_s=timestamp_s,
                is_known=f.is_known,
            )

        if allow_human and vstate.target_human is not None:
            h = vstate.target_human
            # Head bbox proxy is ~32% of full human body height
            head_size = max(32.0, min(float(h.w), float(h.h) * 0.32))
            return cls(
                kind="human",
                label="human_head",
                cx=h.head_cx,
                cy=h.head_cy,
                w=head_size,
                h=head_size,
                confidence=h.confidence,
                frame_width=vstate.frame_width,
                frame_height=vstate.frame_height,
                timestamp_s=timestamp_s,
                is_waving=h.is_waving,
            )

        if allow_object and vstate.target_object is not None:
            o = vstate.target_object
            return cls(
                kind="motion" if o.source == "motion" else "object",
                label=o.label,
                cx=o.cx,
                cy=o.cy,
                w=float(max(1, o.w)),
                h=float(max(1, o.h)),
                confidence=o.confidence,
                frame_width=vstate.frame_width,
                frame_height=vstate.frame_height,
                timestamp_s=timestamp_s,
            )

        return None


class VisualMotionCalculation(BaseModel):
    """Structured motion solution dynamically computed from image recognition data."""

    should_move: bool
    reason: str
    target_kind: str
    target_label: str
    filtered_cx: float
    filtered_cy: float
    velocity_px_s: tuple[float, float] = (0.0, 0.0)
    error_x_px: float = 0.0
    error_y_px: float = 0.0
    angular_error_x_deg: float = 0.0
    angular_error_y_deg: float = 0.0
    estimated_distance_scale: float = 0.0
    adaptive_gain_x: float = 0.0
    adaptive_gain_y: float = 0.0
    delta_pan_deg: float = 0.0
    delta_tilt_deg: float = 0.0
    recommended_joints: list[int]
    recommended_duration_ms: int = 320
    settle_until_s: float = 0.0
    is_locked: bool = False


class DynamicVisualController:
    """
    Stateful dynamic vision-to-motion calculation engine for DOFBOT 6-DOF eye-on-hand arm.

    Can be invoked directly as a Python API (`controller.compute(observation)`), wired into
    `PlannerAgent` / `DogBehaviorEngine`, or called externally via the `dofbot_calculate_visual_motion`
    MCP tool.
    """

    def __init__(self, config: DofbotConfig):
        self.config = config
        self.pan_deg: float = 90.0
        self.shoulder_deg: int = 120
        self.tilt_total_deg: float = 85.0
        self.wrist_roll_deg: int = 90
        self.gripper_deg: int = 30

        # Adaptive EMA filter & target memory state
        self._filt_cx: float | None = None
        self._filt_cy: float | None = None
        self._filt_w: float | None = None
        self._filt_h: float | None = None
        self._vx_px_s: float = 0.0
        self._vy_px_s: float = 0.0
        self._last_obs_ts: float = 0.0
        self._last_target_key: str = ""
        self._last_err_x: float = 0.0
        self._last_err_y: float = 0.0

        # Hysteresis lock flags (prevent hunting once centered)
        self._locked_x: bool = False
        self._locked_y: bool = False

        # Move-settle latency suppression window
        self._settle_until_s: float = 0.0

    def sync_pose(self, pose: list[int], *, clear_filter: bool = True) -> list[int]:
        """Synchronize internal continuous joint model from a 6-DOF pose."""
        if len(pose) == 6:
            self.pan_deg = float(pose[0])
            self.shoulder_deg = int(pose[1])
            self.tilt_total_deg = float(pose[2] + pose[3])
            self.wrist_roll_deg = int(pose[4])
            self.gripper_deg = int(pose[5])
        if clear_filter:
            self.reset_filter()
        return self.current_joints()

    def reset_filter(self) -> None:
        """Clear EMA filter, velocity estimate, and hysteresis lock state."""
        self._filt_cx = None
        self._filt_cy = None
        self._filt_w = None
        self._filt_h = None
        self._vx_px_s = 0.0
        self._vy_px_s = 0.0
        self._last_obs_ts = 0.0
        self._last_target_key = ""
        self._last_err_x = 0.0
        self._last_err_y = 0.0
        self._locked_x = False
        self._locked_y = False

    def mark_motion_sent(self, duration_ms: int, *, now: float | None = None) -> float:
        """Record an outgoing robot move so stale frames during motion+latency are ignored."""
        ts = time.monotonic() if now is None else now
        self._settle_until_s = ts + (duration_ms / 1000.0) + self.config.camera_latency_s
        return self._settle_until_s

    def is_settling(self, *, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        return ts < self._settle_until_s

    def current_joints(self) -> list[int]:
        s3 = int(round(max(0.0, min(160.0, self.tilt_total_deg * 0.45))))
        s4 = int(round(max(0.0, min(170.0, self.tilt_total_deg * 0.55))))
        return [
            int(round(max(10.0, min(170.0, self.pan_deg)))),
            int(max(60, min(145, self.shoulder_deg))),
            s3,
            s4,
            int(max(0, min(270, self.wrist_roll_deg))),
            int(max(0, min(180, self.gripper_deg))),
        ]

    def compute(
        self,
        observation: VisualTargetObservation,
        *,
        current_pose: list[int] | None = None,
        now: float | None = None,
        from_search: bool = False,
        bypass_settle: bool = False,
        commit_state: bool = True,
    ) -> VisualMotionCalculation:
        """
        Dynamically compute smooth 6-DOF camera-following joints from an image-recognition target.

        Parameters
        ----------
        observation:
            Detected face, human head, COCO object, or salient motion region.
        current_pose:
            Optional external 6-DOF pose `[s1..s6]` to anchor this calculation (does not wipe filter).
        now:
            Optional monotonic timestamp in seconds (useful for deterministic simulation/tests).
        from_search:
            Set True on the first detection acquired during Find/Search so the robot glides
            decisively onto the recognized target without stale search lag.
        bypass_settle:
            Ignore the post-move settle window (useful for stateless API queries).
        commit_state:
            If True, updates internal continuous pan/tilt & settle window when `should_move=True`.
        """
        ts = (
            observation.timestamp_s
            if observation.timestamp_s is not None
            else (time.monotonic() if now is None else now)
        )

        if current_pose is not None and len(current_pose) == 6:
            # Keep internal sub-degree model aligned if external pose drifted significantly
            cur = self.current_joints()
            if max(abs(cur[i] - current_pose[i]) for i in range(6)) >= 3:
                self.sync_pose(current_pose, clear_filter=False)

        # 1. Latency settle window: never double-step on stale MJPEG frames from mid-move
        if not bypass_settle and not from_search and ts < self._settle_until_s:
            return VisualMotionCalculation(
                should_move=False,
                reason="settling_after_move",
                target_kind=observation.kind,
                target_label=observation.label,
                filtered_cx=round(self._filt_cx if self._filt_cx is not None else observation.cx, 1),
                filtered_cy=round(self._filt_cy if self._filt_cy is not None else observation.cy, 1),
                velocity_px_s=(round(self._vx_px_s, 1), round(self._vy_px_s, 1)),
                error_x_px=round(self._last_err_x, 1),
                error_y_px=round(self._last_err_y, 1),
                recommended_joints=self.current_joints(),
                recommended_duration_ms=self.config.track_move_ms,
                settle_until_s=self._settle_until_s,
                is_locked=self._locked_x and self._locked_y,
            )

        # 2. Adaptive EMA low-pass filtering & velocity estimation
        target_key = f"{observation.kind}:{observation.label}"
        dt = ts - self._last_obs_ts if self._last_obs_ts > 0 else 0.0
        fresh_target = (
            self._filt_cx is None
            or from_search
            or target_key != self._last_target_key
            or dt > self.config.target_memory_s
            or dt < 0.0
        )

        if fresh_target:
            filt_cx, filt_cy = float(observation.cx), float(observation.cy)
            filt_w, filt_h = float(observation.w), float(observation.h)
            vx, vy = 0.0, 0.0
            locked_x, locked_y = False, False
        else:
            assert self._filt_cx is not None and self._filt_cy is not None
            assert self._filt_w is not None and self._filt_h is not None
            jump_px = math.hypot(observation.cx - self._filt_cx, observation.cy - self._filt_cy)
            # Low alpha near rest (kills jitter), higher alpha on real motion (stays crisp)
            alpha = self.config.ema_alpha_min + min(1.0, jump_px / 140.0) * (
                self.config.ema_alpha_max - self.config.ema_alpha_min
            )
            filt_cx = alpha * observation.cx + (1.0 - alpha) * self._filt_cx
            filt_cy = alpha * observation.cy + (1.0 - alpha) * self._filt_cy
            filt_w = 0.35 * observation.w + 0.65 * self._filt_w
            filt_h = 0.35 * observation.h + 0.65 * self._filt_h

            if dt >= 0.03:
                raw_vx = (filt_cx - self._filt_cx) / dt
                raw_vy = (filt_cy - self._filt_cy) / dt
                vx = 0.4 * raw_vx + 0.6 * self._vx_px_s
                vy = 0.4 * raw_vy + 0.6 * self._vy_px_s
            else:
                vx, vy = self._vx_px_s, self._vy_px_s
            locked_x, locked_y = self._locked_x, self._locked_y

        # 3. Pixel error & FOV-calibrated angular error
        err_x = (observation.frame_width / 2.0) - filt_cx   # +err_x => target left => pan +
        err_y = (observation.frame_height / 2.0) - filt_cy  # +err_y => target up   => tilt +

        ang_x = (err_x / float(observation.frame_width)) * self.config.camera_hfov_deg
        ang_y = (err_y / float(observation.frame_height)) * self.config.camera_vfov_deg

        # 4. Per-axis hysteresis deadband (Schmitt trigger prevents center jitter)
        enter_x = float(self.config.deadband_enter_px)
        exit_x = float(max(self.config.deadband_exit_px, self.config.deadband_enter_px + 10))
        enter_y = max(24.0, enter_x * 0.85)
        exit_y = max(44.0, exit_x * 0.85)

        if locked_x:
            if abs(err_x) > exit_x:
                locked_x = False
        elif abs(err_x) <= enter_x:
            locked_x = True

        if locked_y:
            if abs(err_y) > exit_y:
                locked_y = False
        elif abs(err_y) <= enter_y:
            locked_y = True

        # 5. Bounding-box distance proxy -> adaptive damping gain
        frame_area = float(max(1, observation.frame_width * observation.frame_height))
        area_ratio = max(0.004, min(0.65, (filt_w * filt_h) / frame_area))
        # Closer/larger target -> gentler damping (0.40); farther/smaller -> crisper gain (0.62)
        dist_factor = 1.0 - min(1.0, max(0.0, (area_ratio - 0.02) / 0.16))
        base_gain = 0.40 + 0.22 * dist_factor
        if from_search:
            base_gain = min(0.74, base_gain + 0.14)
        # Scale gently by detector confidence
        conf_scale = 0.75 + 0.25 * max(0.0, min(1.0, observation.confidence))
        gain_x = base_gain * conf_scale
        gain_y = base_gain * conf_scale * 1.10  # tilt_total splits across S3+S4

        # 6. Compute damped angular deltas (+ bounded velocity lead for genuinely moving targets)
        max_step = self.config.max_tracking_step_deg * (1.45 if from_search else 1.0)
        delta_pan = 0.0
        delta_tilt = 0.0

        if not locked_x:
            lead_x_deg = 0.0
            if abs(vx) > 70.0 and not from_search:
                # Target moving right (+vx) means camera must pan right (-delta_pan)
                lead_px = -vx * 0.12
                lead_x_deg = max(-2.5, min(2.5, (lead_px / observation.frame_width) * self.config.camera_hfov_deg))
            raw_dx = ang_x * gain_x + lead_x_deg
            delta_pan = max(-max_step, min(max_step, raw_dx))
            if abs(delta_pan) < 1.2:
                delta_pan = 0.0

        if not locked_y:
            lead_y_deg = 0.0
            if abs(vy) > 70.0 and not from_search:
                lead_py = -vy * 0.12
                lead_y_deg = max(-2.5, min(2.5, (lead_py / observation.frame_height) * self.config.camera_vfov_deg))
            raw_dy = ang_y * gain_y + lead_y_deg
            delta_tilt = max(-max_step * 1.35, min(max_step * 1.35, raw_dy))
            if abs(delta_tilt) < 1.5:
                delta_tilt = 0.0

        # 7. Project onto 6-DOF joint state (full vertical range: +70° up to -65° down below horizon!)
        # Camera pitch from horizon ≈ (s2 + s3 + s4 - 180):
        # - Looking deeply DOWN: allow s3+s4 all the way to 0° and lean shoulder S2 gently forward (down to 66°)
        # - Looking UP: allow s3+s4 up to 260° and bring shoulder S2 back toward upright (105..125°)
        new_pan = max(10.0, min(170.0, self.pan_deg + delta_pan))
        new_tilt = max(0.0, min(260.0, self.tilt_total_deg + delta_tilt))
        new_shoulder = self.shoulder_deg
        if new_tilt < 45.0 and delta_tilt < 0 and new_shoulder > 66:
            new_shoulder = max(66, new_shoulder - max(2, int(abs(delta_tilt) * 0.45)))
        elif new_tilt > 110.0 and delta_tilt > 0 and new_shoulder < 118:
            new_shoulder = min(118, new_shoulder + 2)
        elif 45.0 <= new_tilt <= 110.0 and new_shoulder < 105 and delta_tilt > 0:
            new_shoulder = min(115, new_shoulder + 3)

        actual_pan_delta = new_pan - self.pan_deg
        actual_tilt_delta = new_tilt - self.tilt_total_deg
        should_move = (
            abs(actual_pan_delta) >= 1.2
            or abs(actual_tilt_delta) >= 1.5
            or new_shoulder != self.shoulder_deg
        )

        # Dynamic duration proportional to travel distance -> smooth, non-jerky glide
        max_joint_move = max(abs(actual_pan_delta), abs(actual_tilt_delta * 0.55), abs(new_shoulder - self.shoulder_deg))
        duration_ms = int(max(260, min(720, round(240.0 + max_joint_move * 20.0))))

        # Build candidate joints
        s3 = int(round(max(0.0, min(160.0, new_tilt * 0.45))))
        s4 = int(round(max(0.0, min(170.0, new_tilt * 0.55))))
        joints = [
            int(round(new_pan)),
            int(max(60, min(145, new_shoulder))),
            s3,
            s4,
            int(max(0, min(270, self.wrist_roll_deg))),
            int(max(0, min(180, self.gripper_deg))),
        ]

        # Commit filter + motion state
        if commit_state:
            self._filt_cx = filt_cx
            self._filt_cy = filt_cy
            self._filt_w = filt_w
            self._filt_h = filt_h
            self._vx_px_s = vx
            self._vy_px_s = vy
            self._last_obs_ts = ts
            self._last_target_key = target_key
            self._last_err_x = err_x
            self._last_err_y = err_y
            self._locked_x = locked_x
            self._locked_y = locked_y

            if should_move:
                self.pan_deg = new_pan
                self.tilt_total_deg = new_tilt
                self.shoulder_deg = new_shoulder
                self.mark_motion_sent(duration_ms, now=ts)

        if should_move:
            reason = "acquired_from_search" if from_search else "tracking_step"
        elif locked_x and locked_y:
            reason = "locked_in_deadband"
        else:
            reason = "sub_threshold_step"

        return VisualMotionCalculation(
            should_move=should_move,
            reason=reason,
            target_kind=observation.kind,
            target_label=observation.label,
            filtered_cx=round(filt_cx, 1),
            filtered_cy=round(filt_cy, 1),
            velocity_px_s=(round(vx, 1), round(vy, 1)),
            error_x_px=round(err_x, 1),
            error_y_px=round(err_y, 1),
            angular_error_x_deg=round(ang_x, 2),
            angular_error_y_deg=round(ang_y, 2),
            estimated_distance_scale=round(area_ratio, 4),
            adaptive_gain_x=round(gain_x, 3),
            adaptive_gain_y=round(gain_y, 3),
            delta_pan_deg=round(actual_pan_delta, 2),
            delta_tilt_deg=round(actual_tilt_delta, 2),
            recommended_joints=joints,
            recommended_duration_ms=duration_ms,
            settle_until_s=round(self._settle_until_s, 3),
            is_locked=locked_x and locked_y,
        )

    def predict_continuation_step(self, *, now: float | None = None) -> tuple[list[int], int] | None:
        """
        When a tracked/found target briefly leaves the frame, compute one smooth continuation
        glance in the direction it was moving/exiting before falling back to full room search.
        """
        ts = time.monotonic() if now is None else now
        if self._last_obs_ts <= 0 or (ts - self._last_obs_ts) > self.config.target_memory_s:
            return None
        if abs(self._last_err_x) < 75.0 and abs(self._last_err_y) < 60.0 and math.hypot(self._vx_px_s, self._vy_px_s) < 60.0:
            return None

        # Glancing toward the edge where target disappeared
        pan_dir = (1.0 if self._last_err_x > 0 else -1.0) if abs(self._last_err_x) >= 75.0 else (
            -1.0 if self._vx_px_s > 60.0 else (1.0 if self._vx_px_s < -60.0 else 0.0)
        )
        tilt_dir = (1.0 if self._last_err_y > 0 else -1.0) if abs(self._last_err_y) >= 60.0 else 0.0
        if pan_dir == 0.0 and tilt_dir == 0.0:
            return None

        self.pan_deg = max(12.0, min(168.0, self.pan_deg + pan_dir * 14.0))
        self.tilt_total_deg = max(20.0, min(220.0, self.tilt_total_deg + tilt_dir * 12.0))
        duration_ms = 520
        self.mark_motion_sent(duration_ms, now=ts)
        # Consume continuation so it fires at most once per loss event
        self._last_err_x = 0.0
        self._last_err_y = 0.0
        self._vx_px_s = 0.0
        self._vy_px_s = 0.0
        return self.current_joints(), duration_ms
