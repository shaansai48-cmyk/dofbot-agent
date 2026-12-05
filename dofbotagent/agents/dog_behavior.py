"""
Sitting Dog Companion Behavior Engine (`dofbotagent.agents.dog_behavior`).

Makes the 6-DOF DOFBOT ("Dofbot") behave organically like a sitting dog watching,
inspecting, and interacting with humans and things around the room:
- SITTING_SCAN   : Full vertical sweep from looking UP at standing humans to looking
                   deeply DOWN (>90° from vertical, ~-62° below horizontal) at the table/paws
- HUMAN_WATCH    : Smooth damped human/face following + inquisitive wrist-roll head-tilt (`S5`)
- GRANULAR HANDSHAKE (`align` -> `approach` -> `soft_contact` -> `shake_pump` -> `release`):
                   Reviews live camera state between every small smooth micro-step to smoothly
                   track, approach, softly hold (`S6=82°`), and shake a user's extended hand,
                   aborting cleanly if the hand pulls away!
- GRANULAR HOLD USER-HELD OBJECT (`align` -> `approach` -> `soft_contact` -> `grasp_close` -> `lift`):
                   Detects objects held in a user's hand (`is_held_by_hand`) or presented close,
                   aligns & steps forward smoothly with live camera re-centering at every micro-step,
                   performs a gentle 2-stage grasp (`S6: 22 -> 92 -> 128`), lifts proudly, and
                   preserves `S6=128°` across subsequent looks until asked to drop!
- HAPPY_GREET    : Excited green-LED double-nod + playful wiggle for known faces or waves
- RELAXED_REST   : Gently lowers its head into a calm chin-down sitting watch when quiet,
                   and perks right back up on any human or movement.

Every motion is emitted as a standard `MotionPlan` audited by L3 `SafetyGuardrailEngine`.
"""
import random
import time
from enum import StrEnum
from typing import Literal

from dofbotagent.config import DofbotConfig
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import (
    NAMED_POSES,
    ActionType,
    HumanDetection,
    MotionPlan,
    MotionStep,
    ObjectDetection,
    VisionState,
)
from dofbotagent.domain.visual_engine import (
    DynamicVisualController,
    VisualTargetObservation,
)


class DogMood(StrEnum):
    SITTING_SCAN = "curious"
    HUMAN_WATCH = "attentive"
    HEAD_TILT = "head_tilt"
    HAPPY_GREET = "happy"
    OBJECT_CURIOUS = "inspecting"
    INSPECT_HAND = "sniffing"
    SHAKE_HAND = "shaking_paw"
    HOLDING_OBJECT = "holding"
    RELAXED_REST = "resting"


# Natural sitting-dog glance spots: `(pan_s1, shoulder_s2, elbow_s3, wrist_s4, roll_s5, gripper_s6, label)`
# Note DOFBOT pitch from horizontal ≈ (s2 + s3 + s4 - 180):
#   +46° = looking up at standing person, +14° = seated eye level, -62° = deep downward sniff at table/paws!
DOG_GLANCE_SPOTS: list[tuple[int, int, int, int, int, int, str]] = [
    (90, 118, 28, 48, 90, 35, "center_alert"),            # pitch +14° (seated human eye level)
    (118, 116, 30, 50, 98, 35, "left_room"),              # pitch +16°
    (145, 110, 44, 62, 82, 35, "far_left_high"),          # pitch +36° (standing height left)
    (116, 108, 6, 12, 104, 35, "sniff_left_down"),        # pitch -54° (deep downward look left!)
    (90, 104, 4, 10, 90, 35, "sniff_table_center"),       # pitch -62° (deep downward sniff at table/paws!)
    (58, 116, 30, 50, 82, 35, "right_room"),              # pitch +16°
    (34, 110, 44, 62, 98, 35, "far_right_high"),          # pitch +36° (standing height right)
    (62, 108, 6, 12, 76, 35, "sniff_right_down"),         # pitch -54° (deep downward look right!)
    (92, 106, 52, 68, 90, 35, "look_up_standing"),        # pitch +46° (high upward look)
]

# Everyday light objects Dofbot is willing to try holding when offered/held by user
HOLDABLE_OBJECT_LABELS: set[str] = {
    "cup", "bottle", "cell phone", "remote", "mouse", "apple", "orange", "banana",
    "sports ball", "toothbrush", "book", "teddy bear", "fork", "spoon", "scissors",
    "handbag", "umbrella", "wine glass", "bowl", "tie", "clock", "vase",
}

ReachMode = Literal["none", "hand", "object"]
ReachStage = Literal["idle", "align", "approach", "soft_contact", "grasp_close", "shake_pump", "lift", "release"]


class DogBehaviorEngine:
    """Finite-state-machine companion planner making DOFBOT act like a sitting dog."""

    def __init__(
        self,
        config: DofbotConfig,
        visual_engine: DynamicVisualController,
        *,
        seed: int | None = None,
    ):
        self.config = config
        self.visual = visual_engine
        self._rng = random.Random(seed)

        self.mood: DogMood = DogMood.SITTING_SCAN
        self.focus_label: str = ""
        self._active: bool = False

        # Held-object state (when True, gripper S6 stays closed at 128° across all moves!)
        self.holding_object: bool = False
        self.held_object_label: str = ""
        self._pending_speech: str = ""

        # Granular closed-loop interaction state (perceive -> review -> micro-step -> re-perceive!)
        self._reach_mode: ReachMode = "none"
        self._reach_stage: ReachStage = "idle"
        self._reach_label: str = ""
        self._reach_steps: int = 0
        self._reach_shake_idx: int = 0
        self._reach_last_seen_ts: float = 0.0

        # Timing & organic state bookkeeping
        self._last_activity_ts: float = 0.0
        self._next_glance_ts: float = 0.0
        self._last_spot_idx: int = 0
        self._tilt_return_ts: float = 0.0
        self._tilt_side: int = 1

        # Object inspection & boredom memory
        self._inspecting_label: str = ""
        self._inspect_started_ts: float = 0.0
        self._inspect_tilted: bool = False
        self._last_hold_attempt_ts: float = 0.0
        self._bored_objects: dict[str, float] = {}
        self._object_boredom_s: float = 14.0
        self._object_inspect_max_s: float = 4.2

        # Human greeting, handshake, & head-tilt cooldowns
        self._human_present: bool = False
        self._last_human_tilt_ts: float = 0.0
        self._last_handshake_ts: float = 0.0
        self._greeted_identities: dict[str, float] = {}
        self._greet_cooldown_s: float = 25.0

        # LED state to avoid redundant RGB frames
        self._last_led: str = ""
        self._rest_after_idle_s: float = 32.0

    def _grip_angle(self, relaxed: int = 35) -> int:
        """Keep gripper firmly closed while holding an object so Dofbot never drops it."""
        return 128 if self.holding_object else relaxed

    def consume_spoken_cue(self) -> str:
        """Pop any pending playful spoken remark generated by Dog Mode."""
        cue = self._pending_speech
        self._pending_speech = ""
        return cue

    def _reset_reach(self) -> None:
        self._reach_mode = "none"
        self._reach_stage = "idle"
        self._reach_label = ""
        self._reach_steps = 0
        self._reach_shake_idx = 0
        self._reach_last_seen_ts = 0.0

    def reset(self, *, now: float | None = None) -> MotionPlan:
        """Enter sitting dog posture and initialize organic room-watching timers."""
        ts = time.monotonic() if now is None else now
        self._active = True
        self._reset_reach()
        self.mood = DogMood.HOLDING_OBJECT if self.holding_object else DogMood.SITTING_SCAN
        self.focus_label = self.held_object_label if self.holding_object else ""
        self._last_activity_ts = ts
        self._next_glance_ts = ts + 2.2
        self._last_spot_idx = 0
        self._tilt_return_ts = 0.0
        self._inspecting_label = ""
        self._inspect_started_ts = 0.0
        self._inspect_tilted = False
        self._bored_objects.clear()
        self._human_present = False
        self._last_led = "blue"

        sit = list(NAMED_POSES["dog_sit"][:6])
        sit[5] = self._grip_angle(sit[5])
        self.visual.sync_pose(sit, clear_filter=True)
        self.visual.mark_motion_sent(1000, now=ts)

        return MotionPlan(
            intent_summary="Dog Mode: sit upright alert & look around",
            steps=[
                MotionStep(action=ActionType.SCENARIO, scenario="standard", enabled=True),
                MotionStep(action=ActionType.RGB, rgb_color="blue"),
                MotionStep(action=ActionType.MOVE_ALL, angles=sit, duration_ms=1000),
            ],
            planner_source="dog_behavior",
        )

    def stop(self) -> None:
        self._active = False
        self._reset_reach()
        self.focus_label = ""

    def mark_holding(self, label: str = "object") -> None:
        self.holding_object = True
        self.held_object_label = label
        self.visual.gripper_deg = 128
        self.mood = DogMood.HOLDING_OBJECT
        self.focus_label = label

    def mark_released(self) -> None:
        self.holding_object = False
        self.held_object_label = ""
        self.visual.gripper_deg = 35
        self.mood = DogMood.SITTING_SCAN
        self.focus_label = ""

    def hud_mood_label(self) -> str:
        """Concise mood + granular reach stage badge for the live HUD."""
        if self._reach_mode != "none" and self._reach_stage != "idle":
            return f"{self._reach_mode}:{self._reach_stage}"
        return self.mood.value

    def status_summary(self) -> dict:
        return {
            "active": self._active,
            "mood": self.mood.value,
            "reach_mode": self._reach_mode,
            "reach_stage": self._reach_stage,
            "focus": self.focus_label or "room",
            "holding_object": self.holding_object,
            "held_object_label": self.held_object_label or None,
        }

    def tick(
        self,
        vision_state: VisionState,
        *,
        current_pose: list[int],
        now: float | None = None,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan | None:
        """
        Compute the next sitting-dog behavior `MotionPlan` (or `None` to hold calmly)
        from the current `VisionState`.
        """
        ts = time.monotonic() if now is None else now

        # Respect move-settle window so Dofbot always reviews a fresh settled frame!
        if self.visual.is_settling(now=ts):
            return None

        # ------------------------------------------------------------------
        # Priority 0: Active Granular Closed-Loop Interaction (Hand or User-Held Object)
        # Re-reviews live camera & joint state at EVERY micro-step!
        # ------------------------------------------------------------------
        if self._reach_mode == "object":
            return self._tick_granular_object_hold(vision_state, current_pose=current_pose, now=ts, tracer=tracer)
        if self._reach_mode == "hand":
            return self._tick_granular_handshake(vision_state, current_pose=current_pose, now=ts, tracer=tracer)

        # Check for NEW trigger: user holding an object in hand OR presenting a holdable object close
        offered_obj = self._detect_offered_object(vision_state)
        if offered_obj is not None and not self.holding_object and (ts - self._last_hold_attempt_ts) >= 15.0:
            self._last_activity_ts = ts
            self._tilt_return_ts = 0.0
            self._reach_mode = "object"
            self._reach_stage = "align"
            self._reach_label = offered_obj.label
            self._reach_steps = 0
            self._reach_last_seen_ts = ts
            self._pending_speech = (
                f"Ooh, let me carefully hold that {offered_obj.label}!"
                if offered_obj.is_held_by_hand
                else f"Ooh, let me inspect that {offered_obj.label}!"
            )
            return self._tick_granular_object_hold(vision_state, current_pose=current_pose, now=ts, tracer=tracer)

        # Check for NEW trigger: user offering an outstretched hand for a smooth handshake
        offered_hand = self._detect_offered_hand(vision_state)
        if offered_hand is not None and not self.holding_object and (ts - self._last_handshake_ts) >= 12.0:
            self._last_activity_ts = ts
            self._tilt_return_ts = 0.0
            self._reach_mode = "hand"
            self._reach_stage = "align"
            self._reach_label = "hand"
            self._reach_steps = 0
            self._reach_shake_idx = 0
            self._reach_last_seen_ts = ts
            self._pending_speech = "Ooh, let me shake your hand!"
            return self._tick_granular_handshake(vision_state, current_pose=current_pose, now=ts, tracer=tracer)

        # Finish an inquisitive dog head-tilt by gently straightening S5 back to 90°
        if self._tilt_return_ts > 0.0 and ts >= self._tilt_return_ts:
            self._tilt_return_ts = 0.0
            level_pose = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
            level_pose[4] = 90
            level_pose[5] = self._grip_angle(35)
            self.visual.wrist_roll_deg = 90
            self.visual.gripper_deg = level_pose[5]
            self.visual.mark_motion_sent(380, now=ts)
            if self.mood == DogMood.HEAD_TILT:
                self.mood = (
                    DogMood.HOLDING_OBJECT
                    if self.holding_object
                    else (DogMood.HUMAN_WATCH if self._human_present else DogMood.OBJECT_CURIOUS)
                )
            return MotionPlan(
                intent_summary="Dog Mode: straighten head after curious tilt",
                steps=[MotionStep(action=ActionType.MOVE_ALL, angles=level_pose, duration_ms=380)],
                planner_source="dog_behavior",
                is_tracking_microstep=True,
            )

        # ------------------------------------------------------------------
        # Priority 1: Humans & Faces
        # ------------------------------------------------------------------
        has_human = vision_state.target_face is not None or vision_state.target_human is not None
        if has_human:
            was_human_present = self._human_present
            self._human_present = True
            self._last_activity_ts = ts
            self._inspecting_label = ""

            hum = vision_state.target_human
            is_waving = bool(hum and hum.is_waving)
            known_face = (
                vision_state.target_face
                if (vision_state.target_face and vision_state.target_face.is_known)
                else None
            )

            if is_waving and (ts - self._greeted_identities.get("__wave__", 0.0)) >= 14.0:
                self._greeted_identities["__wave__"] = ts
                self._pending_speech = "Woof! Hi there!"
                return self._build_happy_greet_plan(current_pose, reason="human waving", now=ts, tracer=tracer)

            if known_face is not None and (ts - self._greeted_identities.get(known_face.identity, 0.0)) >= self._greet_cooldown_s:
                self._greeted_identities[known_face.identity] = ts
                self._pending_speech = f"Woof! Hi {known_face.identity}, good to see you!"
                return self._build_happy_greet_plan(
                    current_pose,
                    reason=f"recognized '{known_face.identity}'",
                    now=ts,
                    tracer=tracer,
                )

            obs = VisualTargetObservation.from_vision_state(
                vision_state,
                allow_human=True,
                allow_object=False,
                timestamp_s=ts,
            )
            if obs is None:
                return None

            self.focus_label = obs.label
            calc = self.visual.compute(
                obs,
                current_pose=current_pose,
                now=ts,
                from_search=not was_human_present,
            )

            desired_led = "green" if (known_face is not None or self.holding_object) else "yellow"
            steps: list[MotionStep] = []
            if desired_led != self._last_led:
                self._last_led = desired_led
                steps.append(MotionStep(action=ActionType.RGB, rgb_color=desired_led))  # type: ignore[arg-type]

            if calc.should_move:
                self.mood = DogMood.HOLDING_OBJECT if self.holding_object else DogMood.HUMAN_WATCH
                target_joints = list(calc.recommended_joints)
                target_joints[5] = self._grip_angle(target_joints[5])
                if not was_human_present and (ts - self._last_human_tilt_ts) >= 8.0:
                    self._last_human_tilt_ts = ts
                    self._tilt_side *= -1
                    tilt_angle = 90 + (18 * self._tilt_side)
                    target_joints[4] = tilt_angle
                    self.visual.wrist_roll_deg = tilt_angle
                    self._tilt_return_ts = ts + (calc.recommended_duration_ms / 1000.0) + 1.35
                    self.mood = DogMood.HEAD_TILT
                steps.append(
                    MotionStep(
                        action=ActionType.MOVE_ALL,
                        angles=target_joints,
                        duration_ms=calc.recommended_duration_ms,
                        note=f"Dog watches {obs.kind}:{obs.label}",
                    )
                )
                return self._emit_plan(
                    f"Dog Mode ({self.mood.value}): watching {obs.label} -> {target_joints}",
                    steps,
                    tracer=tracer,
                )

            if not was_human_present and (ts - self._last_human_tilt_ts) >= 8.0:
                self._last_human_tilt_ts = ts
                return self._build_head_tilt_plan(
                    current_pose,
                    label=obs.label,
                    tilt_deg=20,
                    led=desired_led,
                    now=ts,
                    tracer=tracer,
                )

            self.mood = DogMood.HOLDING_OBJECT if self.holding_object else DogMood.HUMAN_WATCH
            if steps:
                return self._emit_plan(f"Dog Mode: attentive LED -> {desired_led}", steps, tracer=tracer)
            return None

        self._human_present = False

        # ------------------------------------------------------------------
        # Priority 2: Interesting Objects & Room Movement ("things")
        # ------------------------------------------------------------------
        candidate_obj = self._pick_interesting_object(vision_state, now=ts)
        if candidate_obj is not None:
            self._last_activity_ts = ts
            label = candidate_obj.label

            if self._inspecting_label != label:
                self._inspecting_label = label
                self._inspect_started_ts = ts
                self._inspect_tilted = False

            inspected_for = ts - self._inspect_started_ts
            if inspected_for >= self._object_inspect_max_s:
                self._bored_objects[label] = ts + self._object_boredom_s
                self._inspecting_label = ""
                self._inspect_tilted = False
                self._next_glance_ts = ts + 0.4
            else:
                self.focus_label = label
                obs = VisualTargetObservation(
                    kind="motion" if candidate_obj.source == "motion" else "object",
                    label=label,
                    cx=candidate_obj.cx,
                    cy=candidate_obj.cy,
                    w=float(max(1, candidate_obj.w)),
                    h=float(max(1, candidate_obj.h)),
                    confidence=candidate_obj.confidence,
                    frame_width=vision_state.frame_width,
                    frame_height=vision_state.frame_height,
                    timestamp_s=ts,
                )
                calc = self.visual.compute(
                    obs,
                    current_pose=current_pose,
                    now=ts,
                    from_search=(inspected_for < 0.6),
                )
                if calc.should_move:
                    self.mood = DogMood.OBJECT_CURIOUS
                    joints = list(calc.recommended_joints)
                    joints[5] = self._grip_angle(joints[5])
                    steps = []
                    if self._last_led != "yellow":
                        self._last_led = "yellow"
                        steps.append(MotionStep(action=ActionType.RGB, rgb_color="yellow"))
                    steps.append(
                        MotionStep(
                            action=ActionType.MOVE_ALL,
                            angles=joints,
                            duration_ms=max(360, calc.recommended_duration_ms),
                            note=f"Dog looks at {label}",
                        )
                    )
                    return self._emit_plan(
                        f"Dog Mode (inspecting '{label}'): look -> {joints}",
                        steps,
                        tracer=tracer,
                    )

                if not self._inspect_tilted:
                    self._inspect_tilted = True
                    return self._build_head_tilt_plan(
                        current_pose,
                        label=label,
                        tilt_deg=24,
                        led="yellow",
                        now=ts,
                        tracer=tracer,
                    )
                self.mood = DogMood.OBJECT_CURIOUS
                return None

        # ------------------------------------------------------------------
        # Priority 3: Quiet Room -> Calm Chin-Down Resting Watch
        # ------------------------------------------------------------------
        idle_s = ts - self._last_activity_ts
        if vision_state.motion_score >= 3.0 and self.mood == DogMood.RELAXED_REST:
            self._last_activity_ts = ts
            self.mood = DogMood.HOLDING_OBJECT if self.holding_object else DogMood.SITTING_SCAN
            self.focus_label = "sound/motion"
            sit = list(NAMED_POSES["dog_sit"][:6])
            sit[0] = int(current_pose[0]) if len(current_pose) == 6 else 90
            sit[5] = self._grip_angle(sit[5])
            self.visual.sync_pose(sit, clear_filter=True)
            self.visual.mark_motion_sent(520, now=ts)
            self._next_glance_ts = ts + 1.8
            self._last_led = "blue"
            return self._emit_plan(
                f"Dog Mode: perked up on room movement -> {sit}",
                [
                    MotionStep(action=ActionType.RGB, rgb_color="blue"),
                    MotionStep(action=ActionType.MOVE_ALL, angles=sit, duration_ms=520),
                ],
                tracer=tracer,
            )

        if idle_s >= self._rest_after_idle_s:
            if self.mood != DogMood.RELAXED_REST:
                self.mood = DogMood.RELAXED_REST
                self.focus_label = "resting"
                pan = int(current_pose[0]) if len(current_pose) == 6 else 90
                rest_watch = [pan, 122, 10, 16, 90, self._grip_angle(30)]
                self.visual.sync_pose(rest_watch, clear_filter=True)
                self.visual.mark_motion_sent(1200, now=ts)
                self._last_led = "off"
                return self._emit_plan(
                    f"Dog Mode (resting): settling into chin-down sitting watch -> {rest_watch}",
                    [
                        MotionStep(action=ActionType.RGB, rgb_color="off"),
                        MotionStep(action=ActionType.MOVE_ALL, angles=rest_watch, duration_ms=1200),
                    ],
                    tracer=tracer,
                )
            return None

        # ------------------------------------------------------------------
        # Priority 4: Organic Sitting-Dog Room Looking Around (UP, FORWARD & DEEP DOWN!)
        # ------------------------------------------------------------------
        if ts >= self._next_glance_ts:
            return self._build_organic_glance_plan(current_pose, now=ts, tracer=tracer)

        return None

    # ======================================================================
    # Granular Closed-Loop State Machine: Handshake & Hold-Hand
    # ======================================================================
    def _tick_granular_handshake(
        self,
        vstate: VisionState,
        *,
        current_pose: list[int],
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan | None:
        """
        Granular tick-by-tick handshake with live visual review between every small move:
        align -> approach (13° shoulder steps + live re-center) -> soft_contact (S6=82°)
        -> shake_pump (3 smooth reviewed pumps) -> release (open & sit).
        """
        self.mood = DogMood.SHAKE_HAND
        self.focus_label = f"hand:{self._reach_stage}"
        cur = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
        hand = self._detect_offered_hand(vstate)

        if hand is not None:
            self._reach_last_seen_ts = now

        # Abort cleanly if user withdraws their hand during align/approach!
        if self._reach_stage in ("align", "approach") and hand is None:
            if (now - self._reach_last_seen_ts) >= 2.2:
                return self._abort_reach_to_sit(cur, reason="hand moved away", now=now, tracer=tracer)
            return None

        # Stage 1: ALIGN (smoothly center camera on offered hand)
        if self._reach_stage == "align":
            assert hand is not None and hand.hand_cx is not None and hand.hand_cy is not None
            err_x = (vstate.frame_width / 2.0) - hand.hand_cx
            err_y = (vstate.frame_height / 2.0) - hand.hand_cy
            if (abs(err_x) <= 58.0 and abs(err_y) <= 58.0) or self._reach_steps >= 3:
                self._reach_stage = "approach"
                self._reach_steps = 0
            else:
                self._reach_steps += 1
                next_pose = self._micro_align_pose(
                    cur,
                    err_x=err_x,
                    err_y=err_y,
                    frame_w=vstate.frame_width,
                    frame_h=vstate.frame_height,
                    gripper=45,
                )
                return self._emit_granular_step(
                    next_pose,
                    duration_ms=420,
                    led="yellow",
                    summary=f"Dog Mode (hand:align #{self._reach_steps}): centering on hand -> {next_pose}",
                    now=now,
                    tracer=tracer,
                )

        # Stage 2: APPROACH (granular 13° forward shoulder reach + live hand re-centering!)
        if self._reach_stage == "approach":
            assert hand is not None and hand.hand_cx is not None and hand.hand_cy is not None
            err_x = (vstate.frame_width / 2.0) - hand.hand_cx
            err_y = (vstate.frame_height / 2.0) - hand.hand_cy
            self._reach_steps += 1

            # Check if paw has reached hand (shoulder forward <= 72° OR close-up hand scale)
            if cur[1] <= 72 or hand.hand_scale >= 0.58 or self._reach_steps > 4:
                self._reach_stage = "soft_contact"
            else:
                next_pose = self._micro_approach_pose(
                    cur,
                    err_x=err_x,
                    err_y=err_y,
                    frame_w=vstate.frame_width,
                    frame_h=vstate.frame_height,
                    target_s2=68,
                    s2_step=13,
                    min_pitch_total=64,
                    gripper=48,
                )
                if next_pose[1] <= 72:
                    self._reach_stage = "soft_contact"
                return self._emit_granular_step(
                    next_pose,
                    duration_ms=460,
                    led="yellow",
                    summary=f"Dog Mode (hand:approach #{self._reach_steps}): reaching smoothly -> {next_pose}",
                    now=now,
                    tracer=tracer,
                )

        # Stage 3: SOFT_CONTACT (gently hold user's hand with safe soft grip S6=82°)
        if self._reach_stage == "soft_contact":
            soft_hold = [cur[0], max(64, cur[1]), cur[2], cur[3], 90, 82]
            self._reach_stage = "shake_pump"
            self._reach_shake_idx = 0
            return self._emit_granular_step(
                soft_hold,
                duration_ms=400,
                led="green",
                summary=f"Dog Mode (hand:soft_contact): gently holding hand (S6=82°) -> {soft_hold}",
                now=now,
                tracer=tracer,
            )

        # Stage 4: SHAKE_PUMP (3 granular up/down handshake pumps)
        if self._reach_stage == "shake_pump":
            self._reach_shake_idx += 1
            if self._reach_shake_idx in (1, 3):
                pump = [cur[0], max(60, cur[1] - 3), min(145, cur[2] + 10), min(155, cur[3] + 10), 90, 82]
                direction = "up"
            else:
                pump = [cur[0], min(78, cur[1] + 4), max(12, cur[2] - 12), max(12, cur[3] - 12), 90, 82]
                direction = "down"
            if self._reach_shake_idx >= 3:
                self._reach_stage = "release"
            return self._emit_granular_step(
                pump,
                duration_ms=340,
                led="green",
                summary=f"Dog Mode (hand:shake #{self._reach_shake_idx} {direction}): shaking paw -> {pump}",
                now=now,
                tracer=tracer,
            )

        # Stage 5: RELEASE (soft open & return smoothly to dog_sit)
        pan = cur[0]
        sit_back = [pan, 118, 28, 48, 90, 35]
        self._reset_reach()
        self._last_handshake_ts = now
        self.mood = DogMood.HUMAN_WATCH
        self._pending_speech = "Woof! Nice shaking hands with you!"
        return self._emit_granular_step(
            sit_back,
            duration_ms=680,
            led="green",
            summary=f"Dog Mode (hand:release): finished handshake, returning to sit -> {sit_back}",
            now=now,
            tracer=tracer,
        )

    # ======================================================================
    # Granular Closed-Loop State Machine: Inspect & Hold User-Held Object
    # ======================================================================
    def _tick_granular_object_hold(
        self,
        vstate: VisionState,
        *,
        current_pose: list[int],
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan | None:
        """
        Granular tick-by-tick grasp for a user-held or presented object:
        align (inspect + center + open wide) -> approach (13° shoulder steps + live re-centering
        & bbox closeness review) -> soft_contact (S6=92°) -> grasp_close (S6=128°) -> lift (proud hold).
        """
        self.mood = DogMood.INSPECT_HAND if self._reach_stage in ("align", "approach") else DogMood.HOLDING_OBJECT
        self.focus_label = f"{self._reach_label}:{self._reach_stage}"
        cur = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
        obj = self._find_tracked_offer_object(vstate, preferred_label=self._reach_label)

        if obj is not None:
            self._reach_last_seen_ts = now
            self._reach_label = obj.label

        # Abort cleanly if user withdraws the object during align/approach!
        if self._reach_stage in ("align", "approach") and obj is None:
            if (now - self._reach_last_seen_ts) >= 2.2:
                return self._abort_reach_to_sit(cur, reason=f"'{self._reach_label}' moved away", now=now, tracer=tracer)
            return None

        frame_area = float(max(1, vstate.frame_width * vstate.frame_height))

        # Stage 1: ALIGN (lean slightly down to inspect + center object + open gripper wide S6=22°)
        if self._reach_stage == "align":
            assert obj is not None
            err_x = (vstate.frame_width / 2.0) - obj.cx
            err_y = (vstate.frame_height / 2.0) - obj.cy
            area_ratio = (obj.w * obj.h) / frame_area

            if (abs(err_x) <= 52.0 and abs(err_y) <= 52.0 and self._reach_steps >= 1) or self._reach_steps >= 3:
                self._reach_stage = "soft_contact" if (area_ratio >= 0.18 and cur[1] <= 84) else "approach"
                self._reach_steps = 0
            else:
                self._reach_steps += 1
                next_pose = self._micro_align_pose(
                    cur,
                    err_x=err_x,
                    err_y=err_y,
                    frame_w=vstate.frame_width,
                    frame_h=vstate.frame_height,
                    gripper=22,
                    lean_s2_cap=96,
                )
                return self._emit_granular_step(
                    next_pose,
                    duration_ms=460,
                    led="yellow",
                    summary=f"Dog Mode (obj:align '{obj.label}' #{self._reach_steps}): inspecting & opening jaw -> {next_pose}",
                    now=now,
                    tracer=tracer,
                )

        # Stage 2: APPROACH (granular 13° forward shoulder reach + live camera re-centering & size check!)
        if self._reach_stage == "approach":
            assert obj is not None
            err_x = (vstate.frame_width / 2.0) - obj.cx
            err_y = (vstate.frame_height / 2.0) - obj.cy
            area_ratio = (obj.w * obj.h) / frame_area
            self._reach_steps += 1

            if cur[1] <= 74 or area_ratio >= 0.18 or self._reach_steps > 4:
                self._reach_stage = "soft_contact"
            else:
                next_pose = self._micro_approach_pose(
                    cur,
                    err_x=err_x,
                    err_y=err_y,
                    frame_w=vstate.frame_width,
                    frame_h=vstate.frame_height,
                    target_s2=70,
                    s2_step=13,
                    min_pitch_total=16,
                    gripper=22,
                )
                if next_pose[1] <= 74:
                    self._reach_stage = "soft_contact"
                return self._emit_granular_step(
                    next_pose,
                    duration_ms=480,
                    led="yellow",
                    summary=(
                        f"Dog Mode (obj:approach '{obj.label}' #{self._reach_steps}, scale={area_ratio:.2f}): "
                        f"reaching smoothly -> {next_pose}"
                    ),
                    now=now,
                    tracer=tracer,
                )

        # Stage 3: SOFT_CONTACT (2-stage gentle grasp step 1: soft touch S6=92° without knocking object!)
        if self._reach_stage == "soft_contact":
            soft_touch = [cur[0], cur[1], cur[2], cur[3], 90, 92]
            self._reach_stage = "grasp_close"
            return self._emit_granular_step(
                soft_touch,
                duration_ms=420,
                led="yellow",
                summary=f"Dog Mode (obj:soft_contact '{self._reach_label}'): gentle initial grasp (S6=92°) -> {soft_touch}",
                now=now,
                tracer=tracer,
            )

        # Stage 4: GRASP_CLOSE (2-stage gentle grasp step 2: secure hold S6=128°)
        if self._reach_stage == "grasp_close":
            secure = [cur[0], cur[1], cur[2], cur[3], 90, 128]
            self._reach_stage = "lift"
            return self._emit_granular_step(
                secure,
                duration_ms=420,
                led="green",
                summary=f"Dog Mode (obj:grasp_close '{self._reach_label}'): securing grip (S6=128°) -> {secure}",
                now=now,
                tracer=tracer,
            )

        # Stage 5: LIFT (proud upright sitting hold, preserving S6=128°!)
        label = self._reach_label or "object"
        proud_hold = [cur[0], 112, 36, 54, 90, 128]
        self._reset_reach()
        self._last_hold_attempt_ts = now
        self.mark_holding(label)
        self._pending_speech = f"Got it! I am holding the {label}!"
        return self._emit_granular_step(
            proud_hold,
            duration_ms=680,
            led="green",
            summary=f"Dog Mode (holding '{label}'): proud lift & hold -> {proud_hold}",
            now=now,
            tracer=tracer,
        )

    def _micro_align_pose(
        self,
        cur: list[int],
        *,
        err_x: float,
        err_y: float,
        frame_w: int,
        frame_h: int,
        gripper: int,
        lean_s2_cap: int | None = None,
    ) -> list[int]:
        """Compute one smooth camera-centering micro-step from live pixel error."""
        dx = max(-10.0, min(10.0, (err_x / float(max(1, frame_w))) * self.config.camera_hfov_deg * 0.58))
        dy = max(-14.0, min(14.0, (err_y / float(max(1, frame_h))) * self.config.camera_vfov_deg * 0.65))
        pan = int(round(max(18.0, min(162.0, cur[0] + dx))))
        tilt_total = max(0.0, min(220.0, float(cur[2] + cur[3]) + dy))
        s2 = cur[1]
        if lean_s2_cap is not None and s2 > lean_s2_cap:
            s2 = max(lean_s2_cap, s2 - 14)
        if tilt_total < 40.0 and dy < 0 and s2 > 68:
            s2 = max(68, s2 - 6)
        s3 = int(round(max(0.0, min(155.0, tilt_total * 0.45))))
        s4 = int(round(max(0.0, min(165.0, tilt_total * 0.55))))
        return [pan, int(max(62, min(135, s2))), s3, s4, 90, gripper]

    def _micro_approach_pose(
        self,
        cur: list[int],
        *,
        err_x: float,
        err_y: float,
        frame_w: int,
        frame_h: int,
        target_s2: int,
        s2_step: int,
        min_pitch_total: int,
        gripper: int,
    ) -> list[int]:
        """Advance shoulder S2 smoothly forward by `s2_step` while live-centering S1 & S3/S4."""
        dx = max(-8.0, min(8.0, (err_x / float(max(1, frame_w))) * self.config.camera_hfov_deg * 0.48))
        dy = max(-10.0, min(10.0, (err_y / float(max(1, frame_h))) * self.config.camera_vfov_deg * 0.52))
        pan = int(round(max(18.0, min(162.0, cur[0] + dx))))
        next_s2 = max(target_s2, cur[1] - s2_step) if cur[1] > target_s2 else cur[1]
        # As S2 leans forward (-Δs2), compensate pitch slightly so camera stays aimed at hand/object!
        s2_delta = cur[1] - next_s2
        tilt_total = max(float(min_pitch_total), min(190.0, float(cur[2] + cur[3]) + dy + s2_delta * 0.55))
        s3 = int(round(max(0.0, min(150.0, tilt_total * 0.45))))
        s4 = int(round(max(0.0, min(160.0, tilt_total * 0.55))))
        return [pan, int(max(62, min(135, next_s2))), s3, s4, 90, gripper]

    def _abort_reach_to_sit(
        self,
        cur: list[int],
        *,
        reason: str,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Gracefully cancel an in-progress reach when the user pulls away."""
        self._reset_reach()
        self.mood = DogMood.SITTING_SCAN
        sit = [cur[0], 118, 28, 48, 90, self._grip_angle(35)]
        return self._emit_granular_step(
            sit,
            duration_ms=640,
            led="blue",
            summary=f"Dog Mode: {reason} -> smoothly returning to sit {sit}",
            now=now,
            tracer=tracer,
        )

    def _emit_granular_step(
        self,
        angles: list[int],
        *,
        duration_ms: int,
        led: str,
        summary: str,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        self.visual.sync_pose(angles, clear_filter=False)
        self.visual.mark_motion_sent(duration_ms, now=now)
        steps: list[MotionStep] = []
        if self._last_led != led:
            self._last_led = led
            steps.append(MotionStep(action=ActionType.RGB, rgb_color=led))  # type: ignore[arg-type]
        steps.append(MotionStep(action=ActionType.MOVE_ALL, angles=angles, duration_ms=duration_ms, note=summary))
        return self._emit_plan(summary, steps, tracer=tracer)

    def _detect_offered_hand(self, vstate: VisionState) -> HumanDetection | None:
        """Find a human offering their hand for a smooth handshake."""
        for hum in vstate.humans:
            if hum.hand_extended and hum.hand_cx is not None and hum.hand_cy is not None and not hum.is_waving:
                return hum
        if (
            vstate.target_human is not None
            and vstate.target_human.hand_extended
            and vstate.target_human.hand_cx is not None
            and vstate.target_human.hand_cy is not None
            and not vstate.target_human.is_waving
        ):
            return vstate.target_human
        return None

    def _detect_offered_object(self, vstate: VisionState) -> ObjectDetection | None:
        """
        Detect either:
        1. A YOLO object explicitly held in/near a user's hand (`is_held_by_hand=True`), OR
        2. A holdable YOLO object presented close & roughly centered in front of Dofbot.
        """
        if not vstate.objects:
            return None
        frame_area = float(max(1, vstate.frame_width * vstate.frame_height))
        cx0 = vstate.frame_width / 2.0

        # Priority A: User literally holding an object in their hand!
        for obj in vstate.objects:
            if obj.source == "yolo" and obj.is_held_by_hand and obj.confidence >= 0.38:
                area_ratio = (obj.w * obj.h) / frame_area
                if area_ratio >= 0.015:
                    return obj

        # Priority B: Close presented object in front of the camera
        for obj in vstate.objects:
            if obj.source != "yolo" or obj.confidence < 0.45:
                continue
            area_ratio = (obj.w * obj.h) / frame_area
            near_center = abs(obj.cx - cx0) <= vstate.frame_width * 0.28
            if area_ratio >= 0.045 and near_center and (obj.label.lower() in HOLDABLE_OBJECT_LABELS or area_ratio >= 0.08):
                return obj
        return None

    def _find_tracked_offer_object(
        self,
        vstate: VisionState,
        *,
        preferred_label: str,
    ) -> ObjectDetection | None:
        """During granular object approach, re-locate the object in the freshly captured frame."""
        yolo_objs = [o for o in vstate.objects if o.source == "yolo"]
        if not yolo_objs:
            return None
        same_label = [o for o in yolo_objs if o.label.lower() == preferred_label.lower()]
        if same_label:
            return max(same_label, key=lambda o: (1 if o.is_held_by_hand else 0, o.confidence))
        in_hand = [o for o in yolo_objs if o.is_held_by_hand]
        if in_hand:
            return in_hand[0]
        return self._detect_offered_object(vstate)

    def _pick_interesting_object(self, vstate: VisionState, *, now: float) -> ObjectDetection | None:
        if not vstate.objects:
            return None
        for obj in vstate.objects:
            bored_until = self._bored_objects.get(obj.label, 0.0)
            if now >= bored_until:
                return obj
        return None

    def _build_head_tilt_plan(
        self,
        current_pose: list[int],
        *,
        label: str,
        tilt_deg: int,
        led: str,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Classic inquisitive dog head-tilt using wrist-roll servo 5 (`S5`)."""
        self.mood = DogMood.HEAD_TILT
        self._tilt_side *= -1
        base = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
        tilted = list(base)
        tilted[4] = max(45, min(135, 90 + tilt_deg * self._tilt_side))
        tilted[5] = self._grip_angle(48)
        self.visual.wrist_roll_deg = tilted[4]
        self.visual.gripper_deg = tilted[5]
        self.visual.mark_motion_sent(460, now=now)
        self._tilt_return_ts = now + 1.65

        steps: list[MotionStep] = []
        if self._last_led != led:
            self._last_led = led
            steps.append(MotionStep(action=ActionType.RGB, rgb_color=led))  # type: ignore[arg-type]
        steps.append(
            MotionStep(
                action=ActionType.MOVE_ALL,
                angles=tilted,
                duration_ms=460,
                note=f"Dog head-tilt at {label}",
            )
        )
        return self._emit_plan(
            f"Dog Mode (head_tilt): curious head-tilt at '{label}' (S5={tilted[4]}°)",
            steps,
            tracer=tracer,
        )

    def _build_happy_greet_plan(
        self,
        current_pose: list[int],
        *,
        reason: str,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Playful sitting-dog happy greeting: excited double-nod + mini-wiggle + green LED."""
        self.mood = DogMood.HAPPY_GREET
        self.focus_label = reason
        base = list(current_pose) if len(current_pose) == 6 else list(NAMED_POSES["dog_sit"][:6])
        pan = max(25, min(155, base[0]))
        sh = max(96, min(124, base[1] - 4))
        s3 = max(12, min(135, base[2]))
        s4 = max(12, min(145, base[3]))

        perk_left = [pan + 8, sh, min(150, s3 + 8), min(160, s4 + 10), 106, self._grip_angle(62)]
        perk_right = [pan - 8, sh, max(4, s3 - 4), max(4, s4 - 6), 74, self._grip_angle(32)]
        settle = [pan, base[1], s3, s4, 90, self._grip_angle(35)]

        self.visual.sync_pose(settle, clear_filter=False)
        self.visual.mark_motion_sent(1350, now=now)
        self._last_led = "green"

        steps = [
            MotionStep(action=ActionType.RGB, rgb_color="green"),
            MotionStep(action=ActionType.MOVE_ALL, angles=perk_left, duration_ms=340, wait_after_ms=260),
            MotionStep(action=ActionType.MOVE_ALL, angles=perk_right, duration_ms=340, wait_after_ms=260),
            MotionStep(action=ActionType.MOVE_ALL, angles=settle, duration_ms=420),
        ]
        return self._emit_plan(
            f"Dog Mode (happy!): playful greeting ({reason})",
            steps,
            tracer=tracer,
        )

    def _build_organic_glance_plan(
        self,
        current_pose: list[int],
        *,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Choose the next natural sitting-dog look-around viewpoint (including deep downward sniffs)."""
        self.mood = DogMood.HOLDING_OBJECT if self.holding_object else DogMood.SITTING_SCAN
        candidates = [i for i in range(len(DOG_GLANCE_SPOTS)) if i != self._last_spot_idx]
        cur_pan = current_pose[0] if len(current_pose) == 6 else 90
        weights = [
            3.0 if abs(DOG_GLANCE_SPOTS[i][0] - cur_pan) <= 55 else 1.2
            for i in candidates
        ]
        spot_idx = self._rng.choices(candidates, weights=weights, k=1)[0]
        self._last_spot_idx = spot_idx

        s1, s2, s3, s4, s5, s6, spot_name = DOG_GLANCE_SPOTS[spot_idx]
        target = [
            max(18, min(162, s1 + self._rng.randint(-4, 4))),
            s2,
            max(0, min(145, s3 + self._rng.randint(-3, 3))),
            max(0, min(155, s4 + self._rng.randint(-3, 3))),
            s5,
            self._grip_angle(s6),
        ]
        self.focus_label = spot_name

        prev = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
        max_delta = max(abs(target[i] - prev[i]) for i in range(6))
        duration_ms = int(max(680, min(1350, 560 + max_delta * 13)))

        self.visual.sync_pose(target, clear_filter=True)
        self.visual.mark_motion_sent(duration_ms, now=now)
        self._next_glance_ts = now + (duration_ms / 1000.0) + self._rng.uniform(2.3, 4.4)

        steps: list[MotionStep] = []
        desired_led = "green" if self.holding_object else "blue"
        if self._last_led != desired_led:
            self._last_led = desired_led
            steps.append(MotionStep(action=ActionType.RGB, rgb_color=desired_led))  # type: ignore[arg-type]
        steps.append(
            MotionStep(
                action=ActionType.MOVE_ALL,
                angles=target,
                duration_ms=duration_ms,
                note=f"Dog glance -> {spot_name}",
            )
        )
        return self._emit_plan(
            f"Dog Mode ({self.mood.value}): glancing toward {spot_name} {target} ({duration_ms}ms)",
            steps,
            tracer=tracer,
        )

    @staticmethod
    def _emit_plan(
        summary: str,
        steps: list[MotionStep],
        *,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        plan = MotionPlan(
            intent_summary=summary,
            steps=steps,
            planner_source="dog_behavior",
            is_tracking_microstep=True,
        )
        if tracer is not None:
            tracer.add_stage(
                stage="L2_DOG_BEHAVIOR_PLANNER",
                status="OK",
                input_data={"mode": "sitting_dog"},
                transformation=summary,
                output_data={"steps": len(steps)},
            )
        return plan
