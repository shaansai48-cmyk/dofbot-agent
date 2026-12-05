"""
Sitting Dog Companion Behavior Engine (`dofbotagent.agents.dog_behavior`).

Makes the 6-DOF DOFBOT ("Dofbot") behave organically like a sitting dog watching,
inspecting, and interacting with humans and things around the room:
- SITTING_SCAN   : Full vertical sweep from looking UP at standing humans to looking
                   deeply DOWN (>90° from vertical, ~-58° below horizontal) at the table/paws
- HUMAN_WATCH    : Smooth damped human/face following + inquisitive wrist-roll head-tilt (`S5`)
- SHAKE_HAND     : Offers its "paw" forward and performs a friendly handshake when a human
                   extends their hand or asks Dofbot to shake hands
- INSPECT_HAND   : Leans forward & downward to sniff/inspect an offered hand or close object
- HOLDING_OBJECT : When an object is presented close in front of Dofbot, opens gripper wide,
                   reaches smoothly, gently grasps (`S6=128`), lifts proudly, and keeps holding
                   it safely across subsequent looks until asked to drop/give back
- HAPPY_GREET    : Excited green-LED double-nod + playful wiggle for known faces or waves
- RELAXED_REST   : Gently lowers its head into a calm chin-down sitting watch when quiet,
                   and perks right back up on any human or movement.

Every motion is emitted as a standard `MotionPlan` audited by L3 `SafetyGuardrailEngine`.
"""
import random
import time
from enum import StrEnum

from dofbotagent.config import DofbotConfig
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import (
    NAMED_POSES,
    ActionType,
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
#   +45° = looking up at standing person, 0° = level forward, -58° = deep downward sniff at table/floor!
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

# Everyday light objects Dofbot is willing to try holding when presented close in front of it
HOLDABLE_OBJECT_LABELS: set[str] = {
    "cup", "bottle", "cell phone", "remote", "mouse", "apple", "orange", "banana",
    "sports ball", "toothbrush", "book", "teddy bear", "fork", "spoon", "scissors",
    "handbag", "umbrella", "wine glass", "bowl",
}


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

        # Timing & organic state bookkeeping
        self._last_activity_ts: float = 0.0
        self._next_glance_ts: float = 0.0
        self._last_spot_idx: int = 0
        self._tilt_return_ts: float = 0.0
        self._tilt_side: int = 1

        # Object inspection, presentation-to-hold, & boredom memory
        self._inspecting_label: str = ""
        self._inspect_started_ts: float = 0.0
        self._inspect_tilted: bool = False
        self._offer_obj_label: str = ""
        self._offer_started_ts: float = 0.0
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

    def reset(self, *, now: float | None = None) -> MotionPlan:
        """Enter sitting dog posture and initialize organic room-watching timers."""
        ts = time.monotonic() if now is None else now
        self._active = True
        self.mood = DogMood.HOLDING_OBJECT if self.holding_object else DogMood.SITTING_SCAN
        self.focus_label = self.held_object_label if self.holding_object else ""
        self._last_activity_ts = ts
        self._next_glance_ts = ts + 2.2
        self._last_spot_idx = 0
        self._tilt_return_ts = 0.0
        self._inspecting_label = ""
        self._inspect_started_ts = 0.0
        self._inspect_tilted = False
        self._offer_obj_label = ""
        self._offer_started_ts = 0.0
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

    def status_summary(self) -> dict:
        return {
            "active": self._active,
            "mood": self.mood.value,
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

        # Respect move-settle window so the dog never twitches mid-move
        if self.visual.is_settling(now=ts):
            return None

        # ------------------------------------------------------------------
        # Priority 0: Object Presented Close ("Given to Dofbot") -> Inspect & Try Holding!
        # ------------------------------------------------------------------
        offered_obj = self._detect_offered_object(vision_state)
        if offered_obj is not None and not self.holding_object and (ts - self._last_hold_attempt_ts) >= 18.0:
            self._last_activity_ts = ts
            if self._offer_obj_label != offered_obj.label:
                self._offer_obj_label = offered_obj.label
                self._offer_started_ts = ts
                # First lean forward & steeply down to inspect/sniff the presented object!
                return self._build_inspect_object_plan(
                    current_pose,
                    obj=offered_obj,
                    frame_w=vision_state.frame_width,
                    now=ts,
                    tracer=tracer,
                )
            if (ts - self._offer_started_ts) >= 0.9:
                # Object stayed presented right in front -> try gently holding it!
                self._last_hold_attempt_ts = ts
                self._offer_obj_label = ""
                self._tilt_return_ts = 0.0
                return self._build_hold_object_plan(
                    current_pose,
                    obj=offered_obj,
                    frame_w=vision_state.frame_width,
                    now=ts,
                    tracer=tracer,
                )
        else:
            self._offer_obj_label = ""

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
        # Priority 1: Humans, Outstretched Hands & Faces
        # ------------------------------------------------------------------
        has_human = vision_state.target_face is not None or vision_state.target_human is not None
        if has_human:
            was_human_present = self._human_present
            self._human_present = True
            self._last_activity_ts = ts
            self._inspecting_label = ""

            # 1a. Outstretched hand offered -> inspect hand & shake hands!
            hum = vision_state.target_human
            if (
                hum is not None
                and hum.hand_extended
                and not self.holding_object
                and (ts - self._last_handshake_ts) >= 14.0
            ):
                self._last_handshake_ts = ts
                return self._build_handshake_plan(
                    current_pose,
                    hand_cx=hum.hand_cx,
                    frame_w=vision_state.frame_width,
                    now=ts,
                    tracer=tracer,
                )

            # 1b. Happy greeting when seeing a wave OR recognizing a known human!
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

            # 1c. Smooth damped human watching via DynamicVisualController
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

            # Even if person is already centered, do a friendly curious head-tilt on fresh sighting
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
                # Chin-down resting posture (pitch ≈ 122 + 10 + 16 - 180 = -32° below horizontal!)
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

    def _detect_offered_object(self, vstate: VisionState) -> ObjectDetection | None:
        """Detect a graspable object being held close & centered right in front of Dofbot."""
        if not vstate.objects:
            return None
        frame_area = float(max(1, vstate.frame_width * vstate.frame_height))
        cx0 = vstate.frame_width / 2.0
        for obj in vstate.objects:
            if obj.source != "yolo" or obj.confidence < 0.48:
                continue
            area_ratio = (obj.w * obj.h) / frame_area
            near_center = abs(obj.cx - cx0) <= vstate.frame_width * 0.24
            if area_ratio >= 0.055 and near_center and (obj.label.lower() in HOLDABLE_OBJECT_LABELS or area_ratio >= 0.09):
                return obj
        return None

    def _pick_interesting_object(self, vstate: VisionState, *, now: float) -> ObjectDetection | None:
        if not vstate.objects:
            return None
        for obj in vstate.objects:
            bored_until = self._bored_objects.get(obj.label, 0.0)
            if now >= bored_until:
                return obj
        return None

    def _pan_toward_x(self, current_pose: list[int], target_cx: float | None, frame_w: int) -> int:
        base_pan = float(current_pose[0]) if len(current_pose) == 6 else 90.0
        if target_cx is None:
            return int(max(20, min(160, round(base_pan))))
        err_x = (frame_w / 2.0) - target_cx
        delta = (err_x / float(max(1, frame_w))) * self.config.camera_hfov_deg * 0.65
        return int(max(20, min(160, round(base_pan + delta))))

    def _build_inspect_object_plan(
        self,
        current_pose: list[int],
        *,
        obj: ObjectDetection,
        frame_w: int,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Lean forward & steeply downward to sniff/inspect a presented object."""
        self.mood = DogMood.INSPECT_HAND
        self.focus_label = obj.label
        pan = self._pan_toward_x(current_pose, obj.cx, frame_w)
        self._tilt_side *= -1
        tilt_roll = 90 + (22 * self._tilt_side)
        # Forward bow & deep downward look (pitch = 82 + 16 + 18 - 180 = -64°!)
        sniff_pose = [pan, 82, 16, 18, tilt_roll, self._grip_angle(28)]
        self.visual.sync_pose(sniff_pose, clear_filter=False)
        self.visual.mark_motion_sent(620, now=now)
        self._tilt_return_ts = now + 1.5
        self._last_led = "yellow"
        self._pending_speech = f"Ooh, let me inspect that {obj.label}!"

        return self._emit_plan(
            f"Dog Mode (sniffing): leaning down to inspect presented '{obj.label}' -> {sniff_pose}",
            [
                MotionStep(action=ActionType.RGB, rgb_color="yellow"),
                MotionStep(action=ActionType.MOVE_ALL, angles=sniff_pose, duration_ms=620),
            ],
            tracer=tracer,
        )

    def _build_hold_object_plan(
        self,
        current_pose: list[int],
        *,
        obj: ObjectDetection,
        frame_w: int,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Open gripper wide, reach toward presented object, gently grasp, and lift proudly!"""
        pan = self._pan_toward_x(current_pose, obj.cx, frame_w)
        open_reach = [pan, 74, 30, 36, 90, 22]
        grasp = [pan, 74, 30, 36, 90, 128]
        proud_hold = [pan, 112, 36, 54, 90, 128]

        self.mark_holding(obj.label)
        self.visual.sync_pose(proud_hold, clear_filter=True)
        self.visual.mark_motion_sent(2000, now=now)
        self._last_led = "green"
        self._pending_speech = f"Got it! I am holding the {obj.label}!"

        return self._emit_plan(
            f"Dog Mode (holding): reaching & gently holding '{obj.label}'!",
            [
                MotionStep(action=ActionType.RGB, rgb_color="yellow"),
                MotionStep(action=ActionType.MOVE_ALL, angles=open_reach, duration_ms=620, wait_after_ms=420),
                MotionStep(action=ActionType.MOVE_ALL, angles=grasp, duration_ms=520, wait_after_ms=300),
                MotionStep(action=ActionType.RGB, rgb_color="green"),
                MotionStep(action=ActionType.MOVE_ALL, angles=proud_hold, duration_ms=680),
            ],
            tracer=tracer,
        )

    def _build_handshake_plan(
        self,
        current_pose: list[int],
        *,
        hand_cx: float | None,
        frame_w: int,
        now: float,
        tracer: PipelineTracer | None = None,
    ) -> MotionPlan:
        """Inspect outstretched hand, extend paw forward, and perform friendly handshake."""
        self.mood = DogMood.SHAKE_HAND
        self.focus_label = "handshake"
        pan = self._pan_toward_x(current_pose, hand_cx, frame_w)
        offer_paw = [pan, 66, 52, 62, 90, 52]
        shake_up = [pan, 62, 64, 72, 90, 74]
        shake_dn = [pan, 70, 44, 52, 90, 74]
        sit_back = [pan, 118, 28, 48, 90, 35]

        self.visual.sync_pose(sit_back, clear_filter=True)
        self.visual.mark_motion_sent(2600, now=now)
        self._last_led = "green"
        self._pending_speech = "Woof! Nice to shake your hand!"

        return self._emit_plan(
            f"Dog Mode (shaking_paw): offering paw & shaking hands at pan={pan}°!",
            [
                MotionStep(action=ActionType.RGB, rgb_color="green"),
                MotionStep(action=ActionType.MOVE_ALL, angles=offer_paw, duration_ms=620, wait_after_ms=350),
                MotionStep(action=ActionType.MOVE_ALL, angles=shake_up, duration_ms=320, wait_after_ms=220),
                MotionStep(action=ActionType.MOVE_ALL, angles=shake_dn, duration_ms=320, wait_after_ms=220),
                MotionStep(action=ActionType.MOVE_ALL, angles=shake_up, duration_ms=320, wait_after_ms=220),
                MotionStep(action=ActionType.MOVE_ALL, angles=sit_back, duration_ms=620),
            ],
            tracer=tracer,
        )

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
