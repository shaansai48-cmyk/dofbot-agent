"""
Agent 3 (L3): Safety Critic & Policy Guardian Agent.
Audits every MotionPlan produced by the L2 Planner Agent against deterministic
hardware limits, velocity caps, and E-STOP lockouts before the L4 Executor runs.
"""
from typing import Optional

from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.guardrails import SafetyGuardrailEngine
from dofbotagent.domain.models import MotionPlan, SafetyVerdict


class SafetyAgent:
    """L3 Safety Critic & Policy Guardian Agent."""

    def __init__(self, config: DofbotConfig):
        self.config = config
        self.engine = SafetyGuardrailEngine(config)

    def review(
        self,
        plan: MotionPlan,
        *,
        current_pose: list[int],
        estop_active: bool,
        tracer: Optional[PipelineTracer] = None,
    ) -> SafetyVerdict:
        verdict = self.engine.audit(
            plan,
            current_pose=current_pose,
            estop_active=estop_active,
        )
        if tracer is not None:
            tracer.add_stage(
                stage="L3_SAFETY_GUARDIAN",
                status=verdict.status,
                input_data={
                    "steps": len(plan.steps),
                    "estop_active": estop_active,
                    "current_pose": current_pose,
                },
                transformation="Deterministic joint envelope, slew-rate & E-STOP audit",
                output_data={
                    "verdict": verdict.status,
                    "violations": verdict.violations,
                    "reason": verdict.reason,
                },
            )
        return verdict
