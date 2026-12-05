"""
Multi-Agent Coordinator (`DofbotMultiAgentOrchestrator`).
Wires all four specialized sub-agents together with Gemina's `PipelineTracer`:
    L1 PerceptionAgent  (robot MJPEG camera stream -> local YuNet+SFace face recognition)
 -> L2 PlannerAgent     (deterministic / LLM / PID visual-servoing motion planning)
 -> L3 SafetyAgent      (hard joint envelopes, slew-rate caps & E-STOP audit)
 -> L4 ExecutorAgent    (Yahboom TCP:6000 actuation & pose telemetry)
"""
import threading
import time
from typing import Optional
import numpy as np

from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.agents.executor_agent import ExecutorAgent
from dofbotagent.agents.perception_agent import PerceptionAgent
from dofbotagent.agents.planner_agent import PlannerAgent
from dofbotagent.agents.safety_agent import SafetyAgent
from dofbotagent.agents.scene_agent import SceneUnderstandingAgent
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.models import (
    ActionType,
    ExecutionResult,
    MotionPlan,
    MotionStep,
    VisionState,
)
from dofbotagent.infrastructure.camera_stream import RobotCameraStream
from dofbotagent.infrastructure.face_recognizer import LocalFaceRecognizer
from dofbotagent.infrastructure.robot_client import (
    DofbotTransport,
    SimulatedDofbotClient,
    YahboomTCPClient,
)


class DofbotMultiAgentOrchestrator:
    """Coordinates L1 Perception, L2 Planner, L3 Safety Guardian, and L4 Executor."""

    def __init__(
        self,
        config: Optional[DofbotConfig] = None,
        *,
        transport: Optional[DofbotTransport] = None,
        camera: Optional[RobotCameraStream] = None,
        recognizer: Optional[LocalFaceRecognizer] = None,
        planner: Optional[PlannerAgent] = None,
    ):
        self.config = config or DofbotConfig.from_env()
        self.transport: DofbotTransport = transport or (
            SimulatedDofbotClient() if self.config.dry_run else YahboomTCPClient(self.config)
        )
        self.camera: RobotCameraStream = camera or RobotCameraStream(
            source=self.config.video_feed_url,
            connect_timeout_s=self.config.connect_timeout_s,
        )
        self.recognizer: LocalFaceRecognizer = recognizer or LocalFaceRecognizer(self.config)

        # Five specialized agents (L1a Perception, L1b VLM Scene, L2 Planner, L3 Safety, L4 Executor)
        self.perception = PerceptionAgent(self.config, self.camera, self.recognizer)
        self.scene = SceneUnderstandingAgent(self.config)
        self.planner = planner or PlannerAgent(self.config)
        self.safety = SafetyAgent(self.config)
        self.executor = ExecutorAgent(self.transport)

        # Closed-loop local facial recognition tracking & human search state
        self._track_stop = threading.Event()
        self._track_thread: Optional[threading.Thread] = None
        self.tracking_active: bool = False
        self.search_active: bool = False
        self.tracking_target_name: Optional[str] = None
        self.greet_on_recognize: bool = False
        self._greeted_identities: dict[str, float] = {}
        self._greet_cooldown_s: float = 20.0
        self._last_seen_human_ts: float = 0.0
        self._last_search_step_ts: float = 0.0
        self._search_step_interval_s: float = 1.4
        self._search_resume_after_lost_s: float = 3.0

    def describe_live_scene(
        self,
        question: str = "Briefly describe what the robot camera sees: any people, where they are, and key objects.",
        *,
        frame: Optional[np.ndarray] = None,
        tracer: Optional[PipelineTracer] = None,
    ) -> str:
        """Capture a live frame from DOFBOT and run local RTX 3080 Ti Ollama VLM scene understanding."""
        if frame is None:
            frame = self.camera.get_latest_frame() or self.camera.grab_single_frame(timeout_s=3.5)
        if frame is None:
            return f"❌ Cannot run VLM scene analysis: camera stream unavailable ({self.config.video_feed_url})."
        return self.scene.analyze_image(frame, question=question, tracer=tracer)

    def initialize_hardware(self) -> str:
        """
        Connect to DOFBOT, ensure hardware servo torque is enabled (in case a prior session
        left E-STOP torque=0 on the robot), and sync the real 6-DOF pose into PID & executor.
        """
        if not self.transport.is_connected():
            self.transport.connect()
        # Re-enable hardware torque on fresh session startup so prior E-STOP doesn't silently block moves
        res_t = self.execute_text("/torque on")
        pose = None
        try:
            pose = self.transport.read_pose()
        except Exception:
            pass
        if pose and len(pose) == 6:
            self.executor.current_pose = list(pose)
            self.planner.pid.reset(pose)
        return f"Hardware ready: torque ON, live pose={self.executor.current_pose} ({res_t.message})"

    def execute_text(
        self,
        text: str,
        *,
        tracer: Optional[PipelineTracer] = None,
    ) -> ExecutionResult:
        """Run full multi-agent pipeline (L2 Plan -> L3 Safety -> L4 Execute) for a text command."""
        own_tracer = tracer is None
        if tracer is None:
            tracer = PipelineTracer(
                flow="dofbot_command",
                source="user",
                prefix="dofbot",
                trace_file_path=self.config.pipeline_trace_path,
            )

        plan = self.planner.plan_from_text(
            text,
            current_pose=self.executor.current_pose,
            vision_state=self.perception.last_state,
            tracer=tracer,
        )

        # Handle orchestrator-level vision/tracking directives cleanly
        if len(plan.steps) == 1:
            step = plan.steps[0]
            if step.action == ActionType.TRACK_START:
                msg = self.start_tracking(target_name=step.target_name, auto_search=True)
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario="local_face_tracking",
                    message=msg,
                )
            if step.action == ActionType.SEARCH_START:
                msg = self.start_tracking(target_name=step.target_name, auto_search=True, start_searching_immediately=True)
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario="human_search",
                    message=msg,
                )
            if step.action == ActionType.SEARCH_STOP:
                self.search_active = False
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario=self.executor.active_scenario,
                    message="⏹️ Human search sweep paused.",
                )
            if step.action == ActionType.TRACK_STOP:
                msg = self.stop_tracking()
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario=self.executor.active_scenario,
                    message=msg,
                )
            if step.action == ActionType.ENROLL_FACE and step.target_name:
                ok, msg = self.perception.enroll_live(step.target_name)
                if own_tracer:
                    tracer.complete("COMPLETED" if ok else "ERROR")
                return ExecutionResult(
                    success=ok,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario=self.executor.active_scenario,
                    message=("✅ " if ok else "❌ ") + msg,
                )

        # Stop active background tracking if user issues an E-STOP or manual movement
        if any(s.action == ActionType.ESTOP for s in plan.steps):
            self.stop_tracking()

        verdict = self.safety.review(
            plan,
            current_pose=self.executor.current_pose,
            estop_active=self.executor.estop_active,
            tracer=tracer,
        )
        result = self.executor.execute(verdict, tracer=tracer)
        if own_tracer:
            tracer.complete("COMPLETED" if result.success else "VETOED_OR_ERROR")
        return result

    def nudge_pan_tilt(
        self,
        delta_pan: float = 0.0,
        delta_tilt: float = 0.0,
        duration_ms: int = 320,
    ) -> ExecutionResult:
        """Manually nudge camera pan/tilt (used by GUI arrows, WASD, or click-to-look)."""
        self.search_active = False
        joints = self.planner.pid.nudge(delta_pan=delta_pan, delta_tilt=delta_tilt)
        plan = MotionPlan(
            intent_summary=f"Manual nudge (d_pan={delta_pan:+.1f}°, d_tilt={delta_tilt:+.1f}°) -> {joints}",
            steps=[MotionStep(action=ActionType.MOVE_ALL, angles=joints, duration_ms=duration_ms)],
            planner_source="manual_ui",
            is_tracking_microstep=True,
        )
        verdict = self.safety.review(
            plan,
            current_pose=self.executor.current_pose,
            estop_active=self.executor.estop_active,
        )
        return self.executor.execute(verdict)

    def tracking_tick(
        self,
        frame: Optional[np.ndarray] = None,
        *,
        target_name: Optional[str] = None,
        tracer: Optional[PipelineTracer] = None,
    ) -> tuple[VisionState, Optional[ExecutionResult]]:
        """
        Execute one closed-loop L1 -> L2 -> L3 -> L4 visual-servoing & human-search cycle:
        1. L1 Perception detects & recognizes faces (and HOG human body cues if no face yet).
        2. If a face/human is seen -> PID locks onto them (and optionally greets known identity).
        3. If NO human is seen and `search_active` is ON -> smoothly sweeps multi-elevation room
           waypoints (tilted UP for sofa/standing height first) until a human/face is acquired!
        """
        effective_target = target_name if target_name is not None else self.tracking_target_name
        if frame is not None:
            vstate = self.perception.analyze_frame(frame, target_name=effective_target, tracer=tracer)
        else:
            vstate, _ = self.perception.perceive_live(target_name=effective_target, tracer=tracer)

        if self.executor.estop_active:
            return vstate, None

        now = time.monotonic()

        # Case 1: Face or human cue found -> lock & track!
        if vstate.target_face is not None or vstate.target_human is not None:
            self._last_seen_human_ts = now

            # Optional autonomous greeting when a known face is recognized OR human waves at robot!
            if self.greet_on_recognize and vstate.target_human is not None and vstate.target_human.is_waving:
                if (now - self._greeted_identities.get("__wave__", 0.0)) >= 10.0:
                    self._greeted_identities["__wave__"] = now
                    wave_plan = MotionPlan(
                        intent_summary="Human waving detected by YOLO11-pose -> waving back!",
                        steps=[
                            MotionStep(action=ActionType.RGB, rgb_color="blue"),
                            MotionStep(action=ActionType.WAVE),
                        ],
                        planner_source="pose_wave_trigger",
                    )
                    verdict = self.safety.review(
                        wave_plan,
                        current_pose=self.executor.current_pose,
                        estop_active=self.executor.estop_active,
                        tracer=tracer,
                    )
                    return vstate, self.executor.execute(verdict, tracer=tracer)

            if self.greet_on_recognize and vstate.target_face is not None and vstate.target_face.is_known:
                ident = vstate.target_face.identity
                if (now - self._greeted_identities.get(ident, 0.0)) >= self._greet_cooldown_s:
                    self._greeted_identities[ident] = now
                    greet_plan = MotionPlan(
                        intent_summary=f"Recognized '{ident}' -> green RGB + nod greeting",
                        steps=[
                            MotionStep(action=ActionType.RGB, rgb_color="green"),
                            MotionStep(action=ActionType.NOD),
                        ],
                        planner_source="identity_trigger",
                    )
                    verdict = self.safety.review(
                        greet_plan,
                        current_pose=self.executor.current_pose,
                        estop_active=self.executor.estop_active,
                        tracer=tracer,
                    )
                    return vstate, self.executor.execute(verdict, tracer=tracer)

            plan = self.planner.plan_visual_tracking_step(vstate, tracer=tracer)
            if not plan.steps:
                return vstate, None
            verdict = self.safety.review(
                plan,
                current_pose=self.executor.current_pose,
                estop_active=self.executor.estop_active,
                tracer=tracer,
            )
            return vstate, self.executor.execute(verdict, tracer=tracer)

        # Case 2: No face/human visible -> autonomous multi-elevation room search if enabled
        if self.search_active:
            lost_for = now - self._last_seen_human_ts if self._last_seen_human_ts > 0 else 999.0
            since_step = now - self._last_search_step_ts
            if lost_for >= self._search_resume_after_lost_s and since_step >= self._search_step_interval_s:
                self._last_search_step_ts = now
                sweep_plan = self.planner.plan_search_sweep_step(tracer=tracer)
                verdict = self.safety.review(
                    sweep_plan,
                    current_pose=self.executor.current_pose,
                    estop_active=self.executor.estop_active,
                    tracer=tracer,
                )
                return vstate, self.executor.execute(verdict, tracer=tracer)

        return vstate, None

    def start_tracking(
        self,
        *,
        target_name: Optional[str] = None,
        greet_on_recognize: bool = False,
        auto_search: bool = True,
        start_searching_immediately: bool = False,
    ) -> str:
        """Start background local facial recognition + PID arm tracking (+ optional human search)."""
        self.tracking_target_name = target_name.lower() if target_name else None
        self.greet_on_recognize = greet_on_recognize
        self.search_active = auto_search
        if start_searching_immediately:
            self._last_seen_human_ts = 0.0
            self._last_search_step_ts = 0.0
            self.planner.pid.reset_search()
        self.camera.start()

        # Move to elevated track_ready pose first
        init_plan = MotionPlan(
            intent_summary="Move to elevated track_ready pose before tracking",
            steps=[
                MotionStep(action=ActionType.SCENARIO, scenario="standard", enabled=True),
                MotionStep(action=ActionType.NAMED_POSE, pose_name="track_ready"),
            ],
            planner_source="orchestrator",
        )
        verdict = self.safety.review(
            init_plan,
            current_pose=self.executor.current_pose,
            estop_active=self.executor.estop_active,
        )
        self.executor.execute(verdict)
        self.planner.pid.reset(self.executor.current_pose)

        if self._track_thread is not None and self._track_thread.is_alive():
            self.tracking_active = True
            return f"🎯 Updated local tracking (target='{self.tracking_target_name or 'any'}', search={'ON' if auto_search else 'OFF'})."

        self._track_stop.clear()
        self.tracking_active = True
        self._track_thread = threading.Thread(
            target=self._tracking_worker,
            name="dofbot-face-tracker",
            daemon=True,
        )
        self._track_thread.start()
        return (
            f"🎯 Local facial recognition tracking STARTED "
            f"(target='{self.tracking_target_name or 'any'}', auto-find-human={'ON' if auto_search else 'OFF'})."
        )

    def stop_tracking(self) -> str:
        was_active = self.tracking_active or self.search_active
        self.tracking_active = False
        self.search_active = False
        self._track_stop.set()
        if self._track_thread is not None:
            self._track_thread.join(timeout=2.0)
            self._track_thread = None
        return "⏹️ Local face tracking & human search stopped." if was_active else "Local face tracking was already idle."

    def _tracking_worker(self) -> None:
        while not self._track_stop.is_set():
            try:
                self.tracking_tick()
            except Exception:
                pass
            self._track_stop.wait(self.config.track_interval_s)

    def shutdown(self) -> None:
        self.stop_tracking()
        self.camera.stop()
        self.transport.close()

    def health_status(self) -> dict:
        robot_ok = self.transport.is_connected() or self.config.dry_run
        cam_ok = self.camera.is_connected
        estop = self.executor.estop_active
        light = "🔴 RED" if estop else ("🟢 GREEN" if robot_ok else "🟡 STANDBY")
        mode = "DRY-RUN" if self.config.dry_run else f"{self.config.host}:{self.config.tcp_port}"
        ticker = (
            f"{light} | DOFBOT({mode}) | Pose={self.executor.current_pose} | "
            f"Track={'ON(' + (self.tracking_target_name or 'any') + ')' if self.tracking_active else 'OFF'} | "
            f"Cam={'LIVE ' + str(self.camera.fps) + 'fps' if cam_ok else 'IDLE'} | "
            f"Faces={self.recognizer.enrolled_names()}"
        )
        return {
            "status": light,
            "robot_connected": robot_ok,
            "camera_connected": cam_ok,
            "estop_active": estop,
            "tracking_active": self.tracking_active,
            "pose": list(self.executor.current_pose),
            "enrolled_faces": self.recognizer.enrolled_names(),
            "vision_backend": self.recognizer.backend_name,
            "ticker_line": ticker,
        }
