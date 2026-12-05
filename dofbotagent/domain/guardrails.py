"""
L3 Deterministic Safety Guardian for DOFBOT Robot Arm.
Enforces hard physical envelopes, e-stop lockouts, safe minimum durations,
and slew-rate caps before any command reaches hardware.
"""
import copy

from dofbotagent.config import DofbotConfig
from dofbotagent.domain.models import (
    NAMED_POSES,
    ActionType,
    MotionPlan,
    MotionStep,
    SafetyVerdict,
)

# Actions permitted even while E-STOP is engaged
ESTOP_EXEMPT_ACTIONS = {
    ActionType.ESTOP,
    ActionType.TORQUE_ON,
    ActionType.READ_POSE,
    ActionType.RGB,
    ActionType.TRACK_STOP,
    ActionType.SEARCH_STOP,
    ActionType.DOG_STOP,
    ActionType.ENROLL_FACE,
    ActionType.NOOP,
}


class SafetyGuardrailEngine:
    """
    Immutable deterministic policy engine auditing every proposed MotionPlan.
    """

    def __init__(self, config: DofbotConfig):
        self.config = config

    def audit(
        self,
        plan: MotionPlan,
        *,
        current_pose: list[int],
        estop_active: bool,
    ) -> SafetyVerdict:
        adjusted_steps: list[MotionStep] = []
        violations: list[str] = []
        was_clamped = False

        if not plan.steps:
            return SafetyVerdict(
                status="APPROVED",
                reason="Empty/read-only plan approved.",
                approved_plan=plan,
            )

        # Rule 0: Reject runaway LLM plans (> 8 steps)
        if plan.planner_source.startswith("llm:") and len(plan.steps) > 8:
            return SafetyVerdict(
                status="VETOED",
                reason=f"LLM plan exceeded safety cap ({len(plan.steps)} > 8 steps). Please be more specific.",
                violations=["EXCESSIVE_LLM_STEPS"],
                approved_plan=MotionPlan(intent_summary="VETOED", steps=[]),
            )

        prev_pose = list(current_pose) if len(current_pose) == 6 else [90, 90, 90, 90, 90, 90]

        for idx, raw_step in enumerate(plan.steps):
            step = copy.deepcopy(raw_step)

            # Rule 1: E-STOP Lockout — veto all motion until torque is explicitly restored
            if estop_active and step.action not in ESTOP_EXEMPT_ACTIONS:
                return SafetyVerdict(
                    status="VETOED",
                    reason=(
                        f"E-STOP is active; step #{idx + 1} ({step.action.value}) blocked. "
                        f"Run `/torque on` to re-enable servo torque before moving."
                    ),
                    violations=["ESTOP_LOCKOUT"],
                    approved_plan=MotionPlan(
                        intent_summary="VETOED by Safety Guardian",
                        steps=[],
                        planner_source=plan.planner_source,
                    ),
                )

            # Rule 2: Single-servo bounds check
            if step.action == ActionType.MOVE_SERVO:
                if step.servo_id is None or step.angle is None:
                    return SafetyVerdict(
                        status="VETOED",
                        reason=f"Step #{idx + 1} MOVE_SERVO missing servo_id or angle.",
                        violations=["INVALID_SERVO_ARGS"],
                        approved_plan=MotionPlan(intent_summary="VETOED", steps=[]),
                    )
                s_idx = step.servo_id - 1
                lo, hi = self.config.joint_min[s_idx], self.config.joint_max[s_idx]
                if step.angle < lo or step.angle > hi:
                    clamped = max(lo, min(hi, step.angle))
                    violations.append(
                        f"Servo {step.servo_id} angle {step.angle}° clamped to [{lo}°, {hi}°] -> {clamped}°"
                    )
                    step.angle = clamped
                    was_clamped = True
                prev_pose[s_idx] = step.angle

            # Rule 3: 6-DOF move bounds + velocity / minimum duration check
            elif step.action == ActionType.MOVE_ALL:
                if not step.angles or len(step.angles) != 6:
                    return SafetyVerdict(
                        status="VETOED",
                        reason=f"Step #{idx + 1} MOVE_ALL requires 6 angles.",
                        violations=["INVALID_6DOF_ARGS"],
                        approved_plan=MotionPlan(intent_summary="VETOED", steps=[]),
                    )
                clamped_angles = []
                for i, ang in enumerate(step.angles):
                    lo, hi = self.config.joint_min[i], self.config.joint_max[i]
                    if ang < lo or ang > hi:
                        c = max(lo, min(hi, ang))
                        violations.append(
                            f"Servo {i + 1} angle {ang}° clamped to [{lo}°, {hi}°] -> {c}°"
                        )
                        clamped_angles.append(c)
                        was_clamped = True
                    else:
                        clamped_angles.append(ang)

                # Anti-slamming minimum duration based on max angular delta (~180°/sec max speed)
                max_delta = max(abs(clamped_angles[i] - prev_pose[i]) for i in range(6))
                min_safe_ms = max(self.config.min_move_ms, int(max_delta * 6))
                if step.duration_ms < min_safe_ms:
                    violations.append(
                        f"Move duration {step.duration_ms}ms too fast for Δ{max_delta}°; raised to {min_safe_ms}ms"
                    )
                    step.duration_ms = min(self.config.max_move_ms, min_safe_ms)
                    was_clamped = True
                elif step.duration_ms > self.config.max_move_ms:
                    step.duration_ms = self.config.max_move_ms
                    was_clamped = True

                step.angles = clamped_angles
                prev_pose = list(clamped_angles)

            # Rule 4: Named pose validation
            elif step.action == ActionType.NAMED_POSE:
                if not step.pose_name or step.pose_name.lower() not in NAMED_POSES:
                    return SafetyVerdict(
                        status="VETOED",
                        reason=f"Unknown named pose '{step.pose_name}'. Valid: {sorted(NAMED_POSES.keys())}",
                        violations=["UNKNOWN_NAMED_POSE"],
                        approved_plan=MotionPlan(intent_summary="VETOED", steps=[]),
                    )
                prev_pose = list(NAMED_POSES[step.pose_name.lower()][:6])

            # Rule 5: Calibration requires explicit intent (never during tracking microsteps)
            elif step.action == ActionType.CALIBRATE_MID and plan.is_tracking_microstep:
                return SafetyVerdict(
                    status="VETOED",
                    reason="Calibration cannot be triggered during tracking loop.",
                    violations=["CALIBRATION_IN_TRACKING"],
                    approved_plan=MotionPlan(intent_summary="VETOED", steps=[]),
                )

            adjusted_steps.append(step)

        approved_plan = MotionPlan(
            intent_summary=plan.intent_summary,
            steps=adjusted_steps,
            planner_source=plan.planner_source,
            rationale=plan.rationale,
            is_tracking_microstep=plan.is_tracking_microstep,
        )
        status = "CLAMPED" if was_clamped else "APPROVED"
        reason = (
            f"Approved with {len(violations)} safety adjustment(s)."
            if was_clamped
            else f"All {len(adjusted_steps)} step(s) within hardware safety bounds."
        )
        return SafetyVerdict(
            status=status,
            reason=reason,
            violations=violations,
            approved_plan=approved_plan,
        )
