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

import numpy as np

from dofbotagent.agents.dog_behavior import DogBehaviorEngine
from dofbotagent.agents.executor_agent import ExecutorAgent
from dofbotagent.agents.perception_agent import PerceptionAgent
from dofbotagent.agents.planner_agent import PlannerAgent
from dofbotagent.agents.safety_agent import SafetyAgent
from dofbotagent.agents.scene_agent import SceneUnderstandingAgent
from dofbotagent.config import DofbotConfig
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import (
    ActionType,
    ExecutionResult,
    MotionPlan,
    MotionStep,
    VisionState,
)
from dofbotagent.domain.visual_engine import (
    DynamicVisualController,
    VisualMotionCalculation,
    VisualTargetObservation,
)
from dofbotagent.infrastructure.camera_stream import RobotCameraStream
from dofbotagent.infrastructure.face_recognizer import LocalFaceRecognizer
from dofbotagent.infrastructure.robot_client import (
    DofbotTransport,
    SimulatedDofbotClient,
    YahboomTCPClient,
)
from dofbotagent.infrastructure.voice_io import DofbotSpeaker, DofbotVoiceAssistant


class DofbotMultiAgentOrchestrator:
    """Coordinates L1 Perception, L2 Planner, L3 Safety Guardian, and L4 Executor."""

    def __init__(
        self,
        config: DofbotConfig | None = None,
        *,
        transport: DofbotTransport | None = None,
        camera: RobotCameraStream | None = None,
        recognizer: LocalFaceRecognizer | None = None,
        planner: PlannerAgent | None = None,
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

        # Dynamic visual calculation engine, Sitting Dog behavior engine, & Voice I/O
        self.visual_engine: DynamicVisualController = self.planner.visual_engine
        self.dog_behavior = DogBehaviorEngine(self.config, self.visual_engine)
        self.speaker = DofbotSpeaker(self.config)
        self.voice_assistant: DofbotVoiceAssistant | None = None

        # Closed-loop local facial recognition tracking, find-object, & Dog Mode state
        self._track_stop = threading.Event()
        self._track_thread: threading.Thread | None = None
        self.tracking_active: bool = False
        self.search_active: bool = False
        self.dog_active: bool = False
        self.tracking_target_name: str | None = None
        self.find_object_label: str | None = None
        self.greet_on_recognize: bool = False
        self._greeted_identities: dict[str, float] = {}
        self._greet_cooldown_s: float = 20.0
        self._last_seen_target_ts: float = 0.0
        self._last_seen_human_ts: float = 0.0
        self._last_search_step_ts: float = 0.0
        self._search_step_interval_s: float = 1.6
        self._search_resume_after_lost_s: float = 2.4
        self._was_searching_last_tick: bool = False

    def calculate_visual_motion(
        self,
        observation: VisualTargetObservation,
        *,
        current_pose: list[int] | None = None,
        from_search: bool = False,
        bypass_settle: bool = False,
        commit_state: bool = False,
    ) -> VisualMotionCalculation:
        """
        Public Dynamic Visual Calculation API: dynamically computes smooth 6-DOF motion
        parameters (FOV angular error, distance-adaptive gain, hysteresis lock, duration,
        and recommended joints) from image-recognition data.
        """
        pose = current_pose if current_pose is not None else list(self.executor.current_pose)
        return self.visual_engine.compute(
            observation,
            current_pose=pose,
            from_search=from_search,
            bypass_settle=bypass_settle,
            commit_state=commit_state,
        )

    def describe_live_scene(
        self,
        question: str = "Briefly describe what the robot camera sees: any people, where they are, and key objects.",
        *,
        frame: np.ndarray | None = None,
        tracer: PipelineTracer | None = None,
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
            self.planner.sync_tracking_pose(pose)
        return f"Hardware ready: torque ON, live pose={self.executor.current_pose} ({res_t.message})"

    def execute_text(
        self,
        text: str,
        *,
        tracer: PipelineTracer | None = None,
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
                target = step.target_name
                enrolled = set(self.recognizer.enrolled_names())
                if target and target.lower() in enrolled:
                    msg = self.start_tracking(
                        target_name=target,
                        auto_search=True,
                        start_searching_immediately=True,
                    )
                else:
                    msg = self.start_tracking(
                        target_name=None,
                        find_object_label=target,
                        auto_search=True,
                        start_searching_immediately=True,
                    )
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario="object_search" if self.find_object_label else "human_search",
                    message=msg,
                )
            if step.action == ActionType.SEARCH_STOP:
                self.search_active = False
                self.find_object_label = None
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario=self.executor.active_scenario,
                    message="⏹️ Search sweep paused.",
                )
            if step.action == ActionType.DOG_START:
                msg = self.start_dog_mode()
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario="dog_mode",
                    message=msg,
                )
            if step.action == ActionType.DOG_STOP:
                msg = self.stop_dog_mode()
                if own_tracer:
                    tracer.complete("COMPLETED")
                return ExecutionResult(
                    success=True,
                    current_pose=list(self.executor.current_pose),
                    estop_active=self.executor.estop_active,
                    active_scenario=self.executor.active_scenario,
                    message=msg,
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
        if result.success:
            if any(s.action == ActionType.HOLD_OBJECT for s in plan.steps):
                self.dog_behavior.mark_holding("object")
            elif any(
                s.action == ActionType.DROP_OBJECT
                or (s.action == ActionType.GRIP and s.grip_state == "open")
                for s in plan.steps
            ):
                self.dog_behavior.mark_released()
            if result.current_pose:
                self.planner.sync_tracking_pose(result.current_pose, clear_filter=False)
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
        self.dog_active = False
        self.dog_behavior.stop()
        joints = self.planner.pid.nudge(delta_pan=delta_pan, delta_tilt=delta_tilt)
        self.visual_engine.sync_pose(joints, clear_filter=True)
        self.visual_engine.mark_motion_sent(duration_ms)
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

    def dog_tick(
        self,
        frame: np.ndarray | None = None,
        *,
        now: float | None = None,
        tracer: PipelineTracer | None = None,
    ) -> tuple[VisionState, ExecutionResult | None]:
        """Execute one sitting-dog companion cycle (L1 Perception -> DogBehaviorEngine -> L3 Safety -> L4 Execute)."""
        ts = time.monotonic() if now is None else now
        moving = self.visual_engine.is_settling(now=ts)
        if frame is not None:
            vstate = self.perception.analyze_frame(
                frame,
                detect_humans=True,
                detect_objects=True,
                camera_moving=moving,
                tracer=tracer,
            )
        else:
            vstate, _ = self.perception.perceive_live(
                camera_moving=moving,
                tracer=tracer,
            )

        if self.executor.estop_active:
            return vstate, None

        plan = self.dog_behavior.tick(
            vstate,
            current_pose=self.executor.current_pose,
            now=ts,
            tracer=tracer,
        )
        if plan is None or not plan.steps:
            return vstate, None

        verdict = self.safety.review(
            plan,
            current_pose=self.executor.current_pose,
            estop_active=self.executor.estop_active,
            tracer=tracer,
        )
        res = self.executor.execute(verdict, tracer=tracer)
        if res.success and res.current_pose:
            self.planner.pid.reset(res.current_pose)
        cue = self.dog_behavior.consume_spoken_cue()
        if cue and (self.config.voice_enabled or (self.voice_assistant is not None and self.voice_assistant.is_running)):
            self.speaker.speak(cue, blocking=False)
        return vstate, res

    def tracking_tick(
        self,
        frame: np.ndarray | None = None,
        *,
        target_name: str | None = None,
        now: float | None = None,
        tracer: PipelineTracer | None = None,
    ) -> tuple[VisionState, ExecutionResult | None]:
        """
        Execute one closed-loop L1 -> L2 -> L3 -> L4 visual-servoing, follow-on-find, or Dog Mode cycle:
        1. If Dog Mode is active -> delegates to `dog_tick()` (organic sitting-dog behavior).
        2. L1 Perception detects faces, humans (YOLO11-pose), and recognized objects (YOLO11n / motion).
        3. If a face, human, or recognized object (in find mode) is seen -> `DynamicVisualController`
           smoothly follows it with hysteresis lock & move-settle latency compensation!
        4. If nothing is visible and `search_active` is ON -> smoothly glances in the last target's
           continuation direction or advances gentle serpentine multi-elevation room waypoints.
        """
        if self.dog_active:
            return self.dog_tick(frame=frame, now=now, tracer=tracer)

        ts = time.monotonic() if now is None else now
        effective_target = target_name if target_name is not None else self.tracking_target_name
        allow_objects = self.search_active or (self.find_object_label is not None)
        moving = self.visual_engine.is_settling(now=ts)

        if frame is not None:
            vstate = self.perception.analyze_frame(
                frame,
                target_name=effective_target,
                target_object_label=self.find_object_label,
                detect_humans=True,
                detect_objects=allow_objects,
                camera_moving=moving,
                tracer=tracer,
            )
        else:
            vstate, _ = self.perception.perceive_live(
                target_name=effective_target,
                target_object_label=self.find_object_label,
                camera_moving=moving,
                tracer=tracer,
            )

        if self.executor.estop_active:
            return vstate, None

        # Determine whether a followable target is present
        has_object_target = allow_objects and (vstate.target_object is not None)
        has_human_or_face = (vstate.target_face is not None) or (vstate.target_human is not None)
        has_any_target = (
            has_object_target
            if self.find_object_label
            else (has_human_or_face or has_object_target)
        )

        # Case 1: Face, human, or recognized object found -> smooth dynamic handoff & follow!
        if has_any_target:
            self._last_seen_target_ts = ts
            if has_human_or_face:
                self._last_seen_human_ts = ts

            # Optional autonomous greeting when a known face is recognized OR human waves at robot!
            if self.greet_on_recognize and vstate.target_human is not None and vstate.target_human.is_waving:
                if (ts - self._greeted_identities.get("__wave__", 0.0)) >= 10.0:
                    self._greeted_identities["__wave__"] = ts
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
                if (ts - self._greeted_identities.get(ident, 0.0)) >= self._greet_cooldown_s:
                    self._greeted_identities[ident] = ts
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

            from_search = self._was_searching_last_tick
            plan = self.planner.plan_visual_tracking_step(
                vstate,
                allow_human_cue=True,
                allow_object_cue=allow_objects,
                preferred_object_label=self.find_object_label,
                from_search=from_search,
                current_pose=self.executor.current_pose,
                now=ts,
                tracer=tracer,
            )
            self._was_searching_last_tick = False
            if not plan.steps:
                return vstate, None
            verdict = self.safety.review(
                plan,
                current_pose=self.executor.current_pose,
                estop_active=self.executor.estop_active,
                tracer=tracer,
            )
            res = self.executor.execute(verdict, tracer=tracer)
            if res.success and res.current_pose:
                self.planner.pid.align_search_to_pan(float(res.current_pose[0]))
            return vstate, res

        # Case 2: No target visible -> smooth serpentine room search if enabled
        if self.search_active:
            last_seen = max(self._last_seen_target_ts, self._last_seen_human_ts)
            lost_for = (ts - last_seen) if last_seen > 0 else 999.0
            since_step = ts - self._last_search_step_ts
            can_step = (self._last_search_step_ts == 0.0) or (not moving)
            if can_step and lost_for >= self._search_resume_after_lost_s and since_step >= self._search_step_interval_s:
                self._last_search_step_ts = ts
                self._was_searching_last_tick = True
                sweep_plan = self.planner.plan_search_sweep_step(
                    current_pose=self.executor.current_pose,
                    now=ts,
                    tracer=tracer,
                )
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
        target_name: str | None = None,
        find_object_label: str | None = None,
        greet_on_recognize: bool = False,
        auto_search: bool = True,
        start_searching_immediately: bool = False,
    ) -> str:
        """Start background smooth visual tracking (+ optional find-human / find-object sweep)."""
        self.dog_active = False
        self.dog_behavior.stop()
        self.tracking_target_name = target_name.lower() if target_name else None
        self.find_object_label = find_object_label.lower() if find_object_label else None
        self.greet_on_recognize = greet_on_recognize
        self.search_active = auto_search
        if start_searching_immediately:
            self._last_seen_target_ts = 0.0
            self._last_seen_human_ts = 0.0
            self._last_search_step_ts = 0.0
            self._was_searching_last_tick = True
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
        self.planner.sync_tracking_pose(self.executor.current_pose)

        target_desc = self.find_object_label or self.tracking_target_name or "any"
        if self._track_thread is not None and self._track_thread.is_alive():
            self.tracking_active = True
            return f"🎯 Updated smooth visual tracking (target='{target_desc}', find={'ON' if auto_search else 'OFF'})."

        self._track_stop.clear()
        self.tracking_active = True
        self._track_thread = threading.Thread(
            target=self._tracking_worker,
            name="dofbot-face-tracker",
            daemon=True,
        )
        self._track_thread.start()
        return (
            f"🎯 Smooth dynamic tracking STARTED "
            f"(target='{target_desc}', auto-find={'ON' if auto_search else 'OFF'})."
        )

    def start_dog_mode(self, *, start_background_worker: bool = True) -> str:
        """Start sitting Dog Mode (lifelike curious companion looking around at humans & things)."""
        self.tracking_active = False
        self.search_active = False
        self.find_object_label = None
        self.dog_active = True
        self.camera.start()

        sit_plan = self.dog_behavior.reset()
        verdict = self.safety.review(
            sit_plan,
            current_pose=self.executor.current_pose,
            estop_active=self.executor.estop_active,
        )
        self.executor.execute(verdict)
        self.planner.pid.reset(self.executor.current_pose)

        if start_background_worker and (self._track_thread is None or not self._track_thread.is_alive()):
            self._track_stop.clear()
            self._track_thread = threading.Thread(
                target=self._tracking_worker,
                name="dofbot-dog-mode",
                daemon=True,
            )
            self._track_thread.start()
        return (
            "🐕 Sitting Dog Mode STARTED — DOFBOT is seated upright, looking around at humans & things "
            "(with curious head-tilts and happy greetings for known faces)."
        )

    def stop_dog_mode(self) -> str:
        was_dog = self.dog_active
        self.dog_active = False
        self.dog_behavior.stop()
        if not self.tracking_active and not self.search_active:
            self._track_stop.set()
            if self._track_thread is not None:
                self._track_thread.join(timeout=2.0)
                self._track_thread = None
        return "⏹️ Sitting Dog Mode stopped." if was_dog else "Sitting Dog Mode was already idle."

    def stop_tracking(self) -> str:
        was_active = self.tracking_active or self.search_active or self.dog_active
        self.tracking_active = False
        self.search_active = False
        self.dog_active = False
        self.find_object_label = None
        self.dog_behavior.stop()
        self._track_stop.set()
        if self._track_thread is not None:
            self._track_thread.join(timeout=2.0)
            self._track_thread = None
        return "⏹️ Tracking, search, and Dog Mode stopped." if was_active else "Tracking was already idle."

    def _tracking_worker(self) -> None:
        while not self._track_stop.is_set():
            try:
                self.tracking_tick()
            except Exception:
                pass
            self._track_stop.wait(self.config.track_interval_s)

    def speak(self, text: str, *, blocking: bool = False) -> bool:
        """Speak text aloud via Dofbot's speaker (TTS)."""
        return self.speaker.speak(text, blocking=blocking)

    def start_voice_mode(self, *, on_command, on_log=None) -> tuple[bool, str]:
        """Start continuous mic listening (wake name: 'Dofbot') + spoken replies."""
        if self.voice_assistant is None:
            self.voice_assistant = DofbotVoiceAssistant(
                self.config,
                on_command=on_command,
                on_log=on_log,
                speaker=self.speaker,
            )
        self.config.voice_enabled = True
        return self.voice_assistant.start()

    def stop_voice_mode(self) -> str:
        self.config.voice_enabled = False
        if self.voice_assistant is None:
            return "Voice mode was already off."
        return self.voice_assistant.stop()

    def shutdown(self) -> None:
        if self.voice_assistant is not None:
            self.voice_assistant.stop()
        self.stop_tracking()
        self.camera.stop()
        self.transport.close()

    def health_status(self) -> dict:
        robot_ok = self.transport.is_connected() or self.config.dry_run
        cam_ok = self.camera.is_connected
        estop = self.executor.estop_active
        light = "🔴 RED" if estop else ("🟢 GREEN" if robot_ok else "🟡 STANDBY")
        mode = "DRY-RUN" if self.config.dry_run else f"{self.config.host}:{self.config.tcp_port}"
        if self.dog_active:
            behavior_str = f"Dog=ON({self.dog_behavior.mood.value})"
        elif self.tracking_active:
            behavior_str = f"Track=ON({self.find_object_label or self.tracking_target_name or 'any'})"
        else:
            behavior_str = "Track=OFF"
        voice_on = bool(self.voice_assistant is not None and self.voice_assistant.is_running)
        ticker = (
            f"{light} | {self.config.robot_name.upper()}({mode}) | Pose={self.executor.current_pose} | "
            f"{behavior_str} | Voice={'ON' if voice_on else 'OFF'} | "
            f"Cam={'LIVE ' + str(self.camera.fps) + 'fps' if cam_ok else 'IDLE'} | "
            f"Faces={self.recognizer.enrolled_names()}"
        )
        return {
            "robot_name": self.config.robot_name,
            "status": light,
            "robot_connected": robot_ok,
            "camera_connected": cam_ok,
            "estop_active": estop,
            "tracking_active": self.tracking_active,
            "dog_active": self.dog_active,
            "dog_mood": self.dog_behavior.mood.value if self.dog_active else "idle",
            "holding_object": self.dog_behavior.holding_object,
            "held_object_label": self.dog_behavior.held_object_label or None,
            "voice_active": voice_on,
            "mic_source": self.config.voice_mic_source,
            "active_mic": self.voice_assistant.active_mic_label if self.voice_assistant else "idle",
            "whisper_model": self.config.voice_whisper_model,
            "voice_task": self.config.voice_task,
            "speaker_backend": self.speaker.backend,
            "visual_locked": bool(self.planner.last_visual_calc and self.planner.last_visual_calc.is_locked),
            "pose": list(self.executor.current_pose),
            "enrolled_faces": self.recognizer.enrolled_names(),
            "vision_backend": self.recognizer.backend_name,
            "ticker_line": ticker,
        }
