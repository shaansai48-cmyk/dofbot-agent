"""
Sitting Dog Companion Behavior Engine (`dofbotagent.agents.dog_behavior`).

Makes the 6-DOF DOFBOT behave organically like a sitting dog watching humans and
interesting things around the room:
- SITTING_SCAN   : Unhurried, varied room glances with natural 2.4–4.6s dwell pauses
- HUMAN_WATCH    : Immediately prioritizes people/faces with smooth damped following
                   (via `DynamicVisualController`) + inquisitive head-tilt (`S5` wrist roll!)
- HAPPY_GREET    : Excited green-LED double-nod + playful wiggle when recognizing a known human or wave
- OBJECT_CURIOUS : Turns to look at recognized objects ("things") or room movement, performs a
                   classic dog head-tilt (`S5 ±22°`), inspects briefly, then gets curious elsewhere
- RELAXED_REST   : Gently lowers its head into a calm resting watch if the room is quiet,
                   and perks right back up on any human or movement.

Every motion is emitted as a standard `MotionPlan` so L3 `SafetyGuardrailEngine` audits
all joint bounds, speeds, and E-STOP lockouts before any command reaches hardware.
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
    RELAXED_REST = "resting"


# Natural sitting-dog glance spots: `(pan_s1, shoulder_s2, elbow_s3, wrist_s4, roll_s5, gripper_s6, label)`
# Varied room heights (people eye-level, doorway/sofa, desk things) with gentle subtle head-tilt personality.
DOG_GLANCE_SPOTS: list[tuple[int, int, int, int, int, int, str]] = [
    (90, 112, 42, 62, 90, 35, "center_alert"),
    (118, 112, 44, 62, 98, 35, "left_room"),
    (145, 110, 48, 66, 82, 35, "far_left_high"),
    (112, 120, 28, 46, 102, 35, "left_desk_things"),
    (82, 112, 45, 64, 90, 35, "center_right_alert"),
    (56, 112, 44, 62, 82, 35, "right_room"),
    (34, 110, 48, 66, 98, 35, "far_right_high"),
    (66, 120, 28, 46, 78, 35, "right_desk_things"),
    (94, 104, 54, 70, 90, 35, "look_up_standing"),
]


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

        # Timing & organic state bookkeeping
        self._last_activity_ts: float = 0.0
        self._next_glance_ts: float = 0.0
        self._last_spot_idx: int = 0
        self._tilt_return_ts: float = 0.0
        self._tilt_side: int = 1

        # Object inspection & boredom memory (avoid staring at the same static mug forever)
        self._inspecting_label: str = ""
        self._inspect_started_ts: float = 0.0
        self._inspect_tilted: bool = False
        self._bored_objects: dict[str, float] = {}
        self._object_boredom_s: float = 14.0
        self._object_inspect_max_s: float = 4.2

        # Human greeting & head-tilt cooldowns
        self._human_present: bool = False
        self._last_human_tilt_ts: float = 0.0
        self._greeted_identities: dict[str, float] = {}
        self._greet_cooldown_s: float = 25.0

        # LED state to avoid redundant RGB frames
        self._last_led: str = ""
        self._rest_after_idle_s: float = 32.0

    def reset(self, *, now: float | None = None) -> MotionPlan:
        """Enter sitting dog posture and initialize organic room-watching timers."""
        ts = time.monotonic() if now is None else now
        self._active = True
        self.mood = DogMood.SITTING_SCAN
        self.focus_label = ""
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
        self.visual.sync_pose(sit, clear_filter=True)
        self.visual.mark_motion_sent(1000, now=ts)

        return MotionPlan(
            intent_summary="Dog Mode: sit upright alert & look around",
            steps=[
                MotionStep(action=ActionType.SCENARIO, scenario="standard", enabled=True),
                MotionStep(action=ActionType.RGB, rgb_color="blue"),
                MotionStep(action=ActionType.NAMED_POSE, pose_name="dog_sit"),
            ],
            planner_source="dog_behavior",
        )

    def stop(self) -> None:
        self._active = False
        self.focus_label = ""

    def status_summary(self) -> dict:
        return {
            "active": self._active,
            "mood": self.mood.value,
            "focus": self.focus_label or "room",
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

        # Finish an inquisitive dog head-tilt by gently straightening S5 back to 90°
        if self._tilt_return_ts > 0.0 and ts >= self._tilt_return_ts:
            self._tilt_return_ts = 0.0
            level_pose = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
            level_pose[4] = 90
            self.visual.wrist_roll_deg = 90
            self.visual.mark_motion_sent(380, now=ts)
            if self.mood == DogMood.HEAD_TILT:
                self.mood = DogMood.HUMAN_WATCH if self._human_present else DogMood.OBJECT_CURIOUS
            return MotionPlan(
                intent_summary="Dog Mode: straighten head after curious tilt",
                steps=[MotionStep(action=ActionType.MOVE_ALL, angles=level_pose, duration_ms=380)],
                planner_source="dog_behavior",
                is_tracking_microstep=True,
            )

        # ------------------------------------------------------------------
        # Priority 1: Humans & Faces (a dog always loves watching people!)
        # ------------------------------------------------------------------
        has_human = vision_state.target_face is not None or vision_state.target_human is not None
        if has_human:
            was_human_present = self._human_present
            self._human_present = True
            self._last_activity_ts = ts
            self._inspecting_label = ""

            # 1a. Happy greeting when seeing a wave OR recognizing a known human!
            is_waving = bool(vision_state.target_human and vision_state.target_human.is_waving)
            known_face = vision_state.target_face if (vision_state.target_face and vision_state.target_face.is_known) else None

            if is_waving and (ts - self._greeted_identities.get("__wave__", 0.0)) >= 14.0:
                self._greeted_identities["__wave__"] = ts
                return self._build_happy_greet_plan(current_pose, reason="human waving", now=ts, tracer=tracer)

            if known_face is not None and (ts - self._greeted_identities.get(known_face.identity, 0.0)) >= self._greet_cooldown_s:
                self._greeted_identities[known_face.identity] = ts
                return self._build_happy_greet_plan(
                    current_pose,
                    reason=f"recognized '{known_face.identity}'",
                    now=ts,
                    tracer=tracer,
                )

            # 1b. First notice of a person -> alert perk + brief inquisitive head-tilt!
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

            desired_led = "green" if (known_face is not None) else "yellow"
            steps: list[MotionStep] = []
            if desired_led != self._last_led:
                self._last_led = desired_led
                steps.append(MotionStep(action=ActionType.RGB, rgb_color=desired_led))  # type: ignore[arg-type]

            if calc.should_move:
                self.mood = DogMood.HUMAN_WATCH
                target_joints = list(calc.recommended_joints)
                # Add a gentle curious head-tilt on fresh acquisition if cooldown passed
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

            self.mood = DogMood.HUMAN_WATCH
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

            # Track how long we've been inspecting this thing so the dog doesn't stare forever
            if self._inspecting_label != label:
                self._inspecting_label = label
                self._inspect_started_ts = ts
                self._inspect_tilted = False

            inspected_for = ts - self._inspect_started_ts
            if inspected_for >= self._object_inspect_max_s:
                # Done sniffing/looking at this object -> cool down and look around again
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
                    steps = []
                    if self._last_led != "yellow":
                        self._last_led = "yellow"
                        steps.append(MotionStep(action=ActionType.RGB, rgb_color="yellow"))
                    steps.append(
                        MotionStep(
                            action=ActionType.MOVE_ALL,
                            angles=calc.recommended_joints,
                            duration_ms=max(360, calc.recommended_duration_ms),
                            note=f"Dog looks at {label}",
                        )
                    )
                    return self._emit_plan(
                        f"Dog Mode (inspecting '{label}'): look -> {calc.recommended_joints}",
                        steps,
                        tracer=tracer,
                    )

                # Once centered on the object, do the classic curious dog head-tilt!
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
        # Priority 3: Quiet Room -> Calm Resting Watch after idle period
        # ------------------------------------------------------------------
        idle_s = ts - self._last_activity_ts
        if vision_state.motion_score >= 3.0 and self.mood == DogMood.RELAXED_REST:
            # Movement woke the dog up -> perk upright!
            self._last_activity_ts = ts
            self.mood = DogMood.SITTING_SCAN
            self.focus_label = "sound/motion"
            sit = list(NAMED_POSES["dog_sit"][:6])
            sit[0] = int(current_pose[0]) if len(current_pose) == 6 else 90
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
                rest_watch = [pan, 128, 22, 42, 90, 30]
                self.visual.sync_pose(rest_watch, clear_filter=True)
                self.visual.mark_motion_sent(1200, now=ts)
                self._last_led = "off"
                return self._emit_plan(
                    f"Dog Mode (resting): settling into calm sitting watch -> {rest_watch}",
                    [
                        MotionStep(action=ActionType.RGB, rgb_color="off"),
                        MotionStep(action=ActionType.MOVE_ALL, angles=rest_watch, duration_ms=1200),
                    ],
                    tracer=tracer,
                )
            return None

        # ------------------------------------------------------------------
        # Priority 4: Organic Sitting-Dog Room Looking Around
        # ------------------------------------------------------------------
        if ts >= self._next_glance_ts:
            return self._build_organic_glance_plan(current_pose, now=ts, tracer=tracer)

        return None

    def _pick_interesting_object(self, vstate: VisionState, *, now: float):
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
        # Subtle ear-perk cue on gripper + slight pitch lift
        tilted[5] = 48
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
        sh = max(96, min(122, base[1] - 4))
        s3 = max(20, min(135, base[2]))
        s4 = max(20, min(145, base[3]))

        perk_left = [pan + 8, sh, min(150, s3 + 8), min(160, s4 + 10), 106, 62]
        perk_right = [pan - 8, sh, max(10, s3 - 4), max(10, s4 - 6), 74, 32]
        settle = [pan, base[1], s3, s4, 90, 35]

        self.visual.sync_pose(settle, clear_filter=False)
        # Account for multi-step greeting duration (~1.5s)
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
        """Choose the next natural sitting-dog look-around viewpoint with varied pause & speed."""
        self.mood = DogMood.SITTING_SCAN
        # Prefer nearby-to-medium viewpoints organically so the dog doesn't whiplash back and forth
        candidates = [i for i in range(len(DOG_GLANCE_SPOTS)) if i != self._last_spot_idx]
        cur_pan = current_pose[0] if len(current_pose) == 6 else 90
        # Weight toward spots within 70° of current pan for natural head-turn flow
        weights = [
            3.0 if abs(DOG_GLANCE_SPOTS[i][0] - cur_pan) <= 55 else 1.2
            for i in candidates
        ]
        spot_idx = self._rng.choices(candidates, weights=weights, k=1)[0]
        self._last_spot_idx = spot_idx

        s1, s2, s3, s4, s5, s6, spot_name = DOG_GLANCE_SPOTS[spot_idx]
        # Subtle organic variation (±4° pan, ±3° pitch) so every glance feels alive, not looped
        target = [
            max(18, min(162, s1 + self._rng.randint(-4, 4))),
            s2,
            max(12, min(145, s3 + self._rng.randint(-3, 3))),
            max(18, min(155, s4 + self._rng.randint(-3, 3))),
            s5,
            s6,
        ]
        self.focus_label = spot_name

        prev = list(current_pose) if len(current_pose) == 6 else self.visual.current_joints()
        max_delta = max(abs(target[i] - prev[i]) for i in range(6))
        duration_ms = int(max(680, min(1350, 560 + max_delta * 13)))

        self.visual.sync_pose(target, clear_filter=True)
        self.visual.mark_motion_sent(duration_ms, now=now)
        # Natural dog observation pause: 2.3s to 4.4s before glancing somewhere else
        self._next_glance_ts = now + (duration_ms / 1000.0) + self._rng.uniform(2.3, 4.4)

        steps: list[MotionStep] = []
        if self._last_led != "blue":
            self._last_led = "blue"
            steps.append(MotionStep(action=ActionType.RGB, rgb_color="blue"))
        steps.append(
            MotionStep(
                action=ActionType.MOVE_ALL,
                angles=target,
                duration_ms=duration_ms,
                note=f"Dog glance -> {spot_name}",
            )
        )
        return self._emit_plan(
            f"Dog Mode (curious): glancing toward {spot_name} {target} ({duration_ms}ms)",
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
