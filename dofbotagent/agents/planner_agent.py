"""
Agent 2 (L2): Motion & Scenario Planner Agent.
Translates:
1. Deterministic robotics commands & common natural language intents (fast, zero-latency).
2. Open-ended natural language requests via Gemina's CognitiveLLMRouter (Cloud Gemini -> Local 16GB Ollama failover)
   into strict Pydantic `MotionPlan` objects.
3. Live `VisionState` face detections into smooth 6-DOF PID visual-servoing `MotionPlan` microsteps.
"""
import re
from typing import Optional

from dofbotagent.core.llm_router import CognitiveLLMRouter
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.kinematics import VisualServoPID
from dofbotagent.domain.models import (
    ActionType,
    MotionPlan,
    MotionStep,
    NAMED_POSES,
    VisionState,
)

PLANNER_SYSTEM_INSTRUCTION = """You are the L2 Motion & Scenario Planner Agent for a 6-DOF Yahboom DOFBOT AI robot arm.
Convert the user's natural-language request into a concise, safe, structured JSON `MotionPlan`.

Hardware facts:
- 6 serial bus servos:
  - servo 1: base pan (0=right, 90=center, 180=left)
  - servo 2: shoulder (0..180, 90=upright, 135=tilted slightly back for looking forward)
  - servo 3: elbow (0..180)
  - servo 4: wrist pitch (0..180)
  - servo 5: wrist roll (0..270, 90=level)
  - servo 6: gripper (30=open, 145=closed)
- Named poses: home, center, look_front, look_down, track_ready, rest
- RGB colors: off, red, green, blue, yellow
- Built-in robot scenarios: standard, face_follow, color_track_red, color_track_green, color_track_blue, color_track_yellow, gesture_action, gesture_stack, snake, garbage
- Gestures: WAVE, NOD, GRIP (grip_state='open'|'close')
- Safety: ESTOP (torque off), TORQUE_ON (torque restore)
- Local facial tracking on host laptop: TRACK_START (optional target_name), TRACK_STOP, ENROLL_FACE (target_name)
- Always use duration_ms >= 400 for multi-joint moves and wait_after_ms between sequential steps.
- CRITICAL RULES:
  - Keep plans concise (1 to 4 steps). Never emit ESTOP or TORQUE_ON unless the user explicitly asks to stop or toggle torque.
  - If the user request is ambiguous or missing required arguments (e.g. just "move" with no target), return ONE step with action="NOOP" and put a helpful clarification prompt in `note`.
  - Never emit MOVE_SERVO without both valid `servo_id` (1..6) and `angle`.
"""


class PlannerAgent:
    """L2 Motion & Scenario Planner Agent."""

    def __init__(
        self,
        config: DofbotConfig,
        llm_router: Optional[CognitiveLLMRouter] = None,
    ):
        self.config = config
        self.pid = VisualServoPID(config)
        self.llm_router = llm_router
        if self.llm_router is None and config.enable_llm_planner:
            self.llm_router = CognitiveLLMRouter(
                api_key=config.gemini_api_key,
                gemini_model=config.gemini_model,
                ollama_model=config.ollama_model,
            )

    def plan_from_text(
        self,
        text: str,
        *,
        current_pose: list[int],
        vision_state: Optional[VisionState] = None,
        tracer: Optional[PipelineTracer] = None,
    ) -> MotionPlan:
        """Translate user text into a structured `MotionPlan`."""
        fast = self._try_deterministic_plan(text)
        if fast is not None:
            if tracer is not None:
                tracer.add_stage(
                    stage="L2_MOTION_PLANNER",
                    status="OK",
                    input_data={"text": text},
                    transformation="Deterministic robotics intent parser",
                    output_data={"intent": fast.intent_summary, "steps": len(fast.steps)},
                )
            return fast

        # Fall back to CognitiveLLMRouter (Gemini -> Local 16GB Ollama) for open-ended requests
        if self.llm_router is not None:
            context_lines = [
                f"Current 6-DOF pose: {current_pose}",
                f"Enrolled faces: {vision_state.enrolled_identities if vision_state else []}",
                f"Visible faces: {[f.identity for f in vision_state.faces] if vision_state else []}",
                f"User request: {text}",
            ]
            try:
                plan, model_used, status = self.llm_router.generate_structured(
                    prompt="\n".join(context_lines),
                    system_instruction=PLANNER_SYSTEM_INSTRUCTION,
                    schema=MotionPlan,
                    temperature=0.1,
                )
                plan.planner_source = f"llm:{model_used} ({status})"
                if tracer is not None:
                    tracer.add_stage(
                        stage="L2_MOTION_PLANNER",
                        status=status,
                        input_data={"text": text, "pose": current_pose},
                        transformation=f"Structured LLM planning via {model_used}",
                        output_data={"intent": plan.intent_summary, "steps": len(plan.steps)},
                    )
                return plan
            except Exception as e:
                if tracer is not None:
                    tracer.add_stage(
                        stage="L2_MOTION_PLANNER",
                        status="FALLBACK_NOOP",
                        input_data={"text": text},
                        transformation=f"LLM planner unavailable ({type(e).__name__})",
                        output_data={"error": str(e)},
                    )

        return MotionPlan(
            intent_summary="Unrecognized command",
            steps=[MotionStep(action=ActionType.NOOP, note="Try /help for supported commands.")],
            planner_source="fallback",
            rationale="Could not parse deterministically and LLM planner is offline.",
        )

    def plan_visual_tracking_step(
        self,
        vision_state: VisionState,
        *,
        allow_human_cue: bool = True,
        tracer: Optional[PipelineTracer] = None,
    ) -> MotionPlan:
        """
        Convert L1 `VisionState` (face OR human body head-cue) into a smooth PID 6-DOF `MotionPlan`.
        """
        if not vision_state.stream_connected:
            return MotionPlan(
                intent_summary="Hold position (stream disconnected)",
                steps=[],
                planner_source="visual_pid",
                is_tracking_microstep=True,
            )

        if vision_state.target_face is not None:
            cx, cy = vision_state.target_face.cx, vision_state.target_face.cy
            label = vision_state.target_face.identity
        elif allow_human_cue and vision_state.target_human is not None:
            cx, cy = vision_state.target_human.head_cx, vision_state.target_human.head_cy
            label = "human_head_cue"
        else:
            return MotionPlan(
                intent_summary="Hold position (no target face/human)",
                steps=[],
                planner_source="visual_pid",
                is_tracking_microstep=True,
            )

        joints, moved, err_x, err_y = self.pid.update(
            cx,
            cy,
            frame_w=vision_state.frame_width,
            frame_h=vision_state.frame_height,
        )
        if not moved:
            return MotionPlan(
                intent_summary=f"Target '{label}' centered within deadband",
                steps=[],
                planner_source="visual_pid",
                is_tracking_microstep=True,
            )

        plan = MotionPlan(
            intent_summary=f"Track '{label}' (err_x={err_x}, err_y={err_y}) -> {joints}",
            steps=[
                MotionStep(
                    action=ActionType.MOVE_ALL,
                    angles=joints,
                    duration_ms=self.config.track_move_ms,
                    note=f"PID track {label}",
                )
            ],
            planner_source="visual_pid",
            is_tracking_microstep=True,
        )
        if tracer is not None:
            tracer.add_stage(
                stage="L2_VISUAL_SERVO_PLANNER",
                status="OK",
                input_data={"target": label, "err": [err_x, err_y]},
                transformation="PID pixel-error -> 6-DOF pan/tilt target",
                output_data={"joints": joints, "duration_ms": self.config.track_move_ms},
            )
        return plan

    def plan_search_sweep_step(self, *, tracer: Optional[PipelineTracer] = None) -> MotionPlan:
        """Generate the next multi-elevation room-scan waypoint to locate a human (sofa/standing/mid)."""
        wp = self.pid.next_search_waypoint()
        plan = MotionPlan(
            intent_summary=f"Search sweep for human -> {wp}",
            steps=[
                MotionStep(
                    action=ActionType.MOVE_ALL,
                    angles=wp,
                    duration_ms=750,
                    note=f"Human search waypoint {wp}",
                )
            ],
            planner_source="human_search_sweep",
            is_tracking_microstep=True,
        )
        if tracer is not None:
            tracer.add_stage(
                stage="L2_HUMAN_SEARCH_PLANNER",
                status="OK",
                input_data={"mode": "room_sweep"},
                transformation="Advance multi-elevation sofa/standing human search waypoint",
                output_data={"joints": wp, "duration_ms": 750},
            )
        return plan

    def _try_deterministic_plan(self, text: str) -> Optional[MotionPlan]:
        raw = text.strip()
        low = raw.lower()

        # Emergency stop / torque
        if low in ("/estop", "estop", "stop", "emergency stop", "halt", "freeze"):
            return MotionPlan(
                intent_summary="Emergency stop (disable servo torque)",
                steps=[
                    MotionStep(action=ActionType.TRACK_STOP),
                    MotionStep(action=ActionType.ESTOP),
                ],
            )
        if low in ("/torque on", "torque on", "enable torque", "resume", "unlock"):
            return MotionPlan(
                intent_summary="Restore servo torque",
                steps=[MotionStep(action=ActionType.TORQUE_ON)],
            )
        if low in ("/torque off", "torque off", "disable torque", "relax"):
            return MotionPlan(
                intent_summary="Release servo torque",
                steps=[MotionStep(action=ActionType.ESTOP)],
            )

        # Read current pose
        if low in ("/pose", "pose", "where are you", "read pose", "read servos"):
            return MotionPlan(
                intent_summary="Read current 6-DOF servo angles",
                steps=[MotionStep(action=ActionType.READ_POSE)],
            )

        # Named poses
        if low in ("/home", "home", "go home", "center", "reset pose"):
            return MotionPlan(
                intent_summary="Move to home pose",
                steps=[MotionStep(action=ActionType.HOME)],
            )
        for pose_key in NAMED_POSES:
            if low in (f"/{pose_key}", pose_key, f"pose {pose_key}", f"go {pose_key}"):
                return MotionPlan(
                    intent_summary=f"Move to named pose '{pose_key}'",
                    steps=[MotionStep(action=ActionType.NAMED_POSE, pose_name=pose_key)],
                )
        if low in ("/look", "look forward", "look front"):
            return MotionPlan(
                intent_summary="Look forward",
                steps=[MotionStep(action=ActionType.NAMED_POSE, pose_name="look_front")],
            )
        if low in ("/look_up", "look up", "tilt up", "look at sofa"):
            return MotionPlan(
                intent_summary="Look upward (sofa/standing height)",
                steps=[MotionStep(action=ActionType.NAMED_POSE, pose_name="look_up")],
            )
        if low in ("look down", "look at table"):
            return MotionPlan(
                intent_summary="Look down at workspace",
                steps=[MotionStep(action=ActionType.NAMED_POSE, pose_name="look_down")],
            )
        if low in ("/find", "find", "find human", "find a human", "find me", "find person", "search", "/search", "scan room"):
            return MotionPlan(
                intent_summary="Start autonomous human search & face tracking",
                steps=[MotionStep(action=ActionType.SEARCH_START)],
            )
        if low in ("/find stop", "/search stop", "stop searching", "stop search"):
            return MotionPlan(
                intent_summary="Stop human search sweep",
                steps=[MotionStep(action=ActionType.SEARCH_STOP)],
            )

        # Expressive gestures: wave, nod, grip
        if low in ("/wave", "wave", "say hello", "greet", "wave hello"):
            return MotionPlan(
                intent_summary="Friendly wave greeting",
                steps=[MotionStep(action=ActionType.WAVE)],
            )
        if low in ("/nod", "nod", "say yes"):
            return MotionPlan(
                intent_summary="Nod head/camera",
                steps=[MotionStep(action=ActionType.NOD)],
            )
        if low in ("/grip open", "open gripper", "open claw", "release"):
            return MotionPlan(
                intent_summary="Open gripper",
                steps=[MotionStep(action=ActionType.GRIP, grip_state="open")],
            )
        if low in ("/grip close", "close gripper", "close claw", "grab"):
            return MotionPlan(
                intent_summary="Close gripper",
                steps=[MotionStep(action=ActionType.GRIP, grip_state="close")],
            )

        # RGB LED: `/rgb green` or `set light red`
        m_rgb = re.match(r"^(?:/rgb|rgb|led|light|set (?:rgb|led|light)(?: to)?)\s+(off|red|green|blue|yellow)$", low)
        if m_rgb:
            color = m_rgb.group(1)
            return MotionPlan(
                intent_summary=f"Set RGB LED to {color}",
                steps=[MotionStep(action=ActionType.RGB, rgb_color=color)],  # type: ignore[arg-type]
            )

        # Single servo: `/servo 1 120` or `move servo 6 to 45`
        m_srv = re.match(r"^(?:/servo|servo|move servo)\s+(\d+)\s+(?:to\s+)?(-?\d+)$", low)
        if m_srv:
            sid, ang = int(m_srv.group(1)), int(m_srv.group(2))
            if 1 <= sid <= 6:
                return MotionPlan(
                    intent_summary=f"Move servo {sid} to {ang}°",
                    steps=[MotionStep(action=ActionType.MOVE_SERVO, servo_id=sid, angle=ang)],
                )

        # 6-DOF move: `/move 90 135 20 25 90 30 [800]`
        m_all = re.match(
            r"^(?:/move|move)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)(?:\s+(\d+))?$",
            low,
        )
        if m_all:
            angles = [int(m_all.group(i)) for i in range(1, 7)]
            ms = int(m_all.group(7)) if m_all.group(7) else 800
            return MotionPlan(
                intent_summary=f"Move all 6 joints to {angles} in {ms}ms",
                steps=[MotionStep(action=ActionType.MOVE_ALL, angles=angles, duration_ms=ms)],
            )

        # Action group: `/action 1`
        m_act = re.match(r"^(?:/action|action group|run action)\s+(\d+)$", low)
        if m_act:
            idx = int(m_act.group(1))
            return MotionPlan(
                intent_summary=f"Run pre-created action group #{idx}",
                steps=[MotionStep(action=ActionType.ACTION_GROUP, action_group_id=idx)],
            )

        # Built-in robot scenario: `/scenario face_follow on`
        m_sc = re.match(r"^(?:/scenario|scenario)\s+([a-z_]+)(?:\s+(on|off|1|0))?$", low)
        if m_sc:
            sc_name = m_sc.group(1)
            en_raw = m_sc.group(2)
            enabled = True if en_raw in (None, "on", "1") else False
            return MotionPlan(
                intent_summary=f"Scenario '{sc_name}' -> {'ON' if enabled else 'OFF'}",
                steps=[MotionStep(action=ActionType.SCENARIO, scenario=sc_name, enabled=enabled)],
            )

        # Calibration: `/calibrate` or `/calibrate 3`
        m_cal = re.match(r"^(?:/calibrate|calibrate)(?:\s+(\d+))?$", low)
        if m_cal:
            sid = int(m_cal.group(1)) if m_cal.group(1) else None
            return MotionPlan(
                intent_summary=f"Calibrate servo midpoint ({sid or 'all'})",
                steps=[MotionStep(action=ActionType.CALIBRATE_MID, servo_id=sid)],
            )

        # Face enrollment: `/enroll alice` or `remember me as alice`
        m_enr = re.match(r"^(?:/enroll|enroll|remember(?:\s+me)?\s+as)\s+([a-zA-Z0-9_-]+)$", raw, re.I)
        if m_enr:
            name = m_enr.group(1).lower()
            return MotionPlan(
                intent_summary=f"Enroll face identity '{name}' from live camera",
                steps=[MotionStep(action=ActionType.ENROLL_FACE, target_name=name)],
            )

        # Local face tracking: `/track`, `/track alice`, `/track stop`, `follow alice`
        if low in ("/track stop", "stop tracking", "stop following", "unfollow"):
            return MotionPlan(
                intent_summary="Stop local facial recognition tracking",
                steps=[MotionStep(action=ActionType.TRACK_STOP)],
            )
        m_trk = re.match(r"^(?:/track|track|follow(?:\s+face)?)(?:\s+([a-zA-Z0-9_-]+))?$", raw, re.I)
        if m_trk:
            target = m_trk.group(1)
            if target and target.lower() in ("me", "face", "any", "anyone", "person"):
                target = None
            return MotionPlan(
                intent_summary=f"Start local facial recognition tracking (target={target or 'any'})",
                steps=[MotionStep(action=ActionType.TRACK_START, target_name=target)],
            )

        # Ambiguous bare verbs should return helpful usage rather than invoking LLM
        if low in ("move", "/move"):
            return MotionPlan(
                intent_summary="Clarify /move syntax",
                steps=[
                    MotionStep(
                        action=ActionType.NOOP,
                        note="Usage: `/move <s1> <s2> <s3> <s4> <s5> <s6> [ms]` (e.g. `/move 90 135 20 25 90 30 800`), or `/servo <1-6> <angle>`.",
                    )
                ],
            )
        if low in ("servo", "/servo"):
            return MotionPlan(
                intent_summary="Clarify /servo syntax",
                steps=[MotionStep(action=ActionType.NOOP, note="Usage: `/servo <1-6> <angle>` (e.g. `/servo 1 120`).")],
            )
        if low in ("rgb", "/rgb"):
            return MotionPlan(
                intent_summary="Clarify /rgb syntax",
                steps=[MotionStep(action=ActionType.NOOP, note="Usage: `/rgb <off|red|green|blue|yellow>`.")],
            )

        return None
