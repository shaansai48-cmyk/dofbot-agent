"""
Agent 4 (L4): Actuator & Telemetry Executor Agent.
Translates safety-approved `MotionPlan` steps into Yahboom TCP port 6000 protocol frames,
executes them via `DofbotTransport` (live hardware or simulator), and tracks robot state.
"""
import time

from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import (
    NAMED_POSES,
    ActionType,
    ExecutionResult,
    MotionPlan,
    SafetyVerdict,
)
from dofbotagent.domain.protocol import (
    encode_action_group,
    encode_calibrate_mid,
    encode_home,
    encode_rgb,
    encode_scenario,
    encode_servo,
    encode_servo6,
    encode_torque,
)
from dofbotagent.infrastructure.robot_client import DofbotTransport


class ExecutorAgent:
    """L4 Hardware Actuator & Telemetry Executor Agent."""

    def __init__(self, transport: DofbotTransport):
        self.transport = transport
        self.current_pose: list[int] = [90, 135, 20, 25, 90, 30]
        self.estop_active: bool = False
        self.active_scenario: str = "Standard"
        self.last_rgb: str = "off"

    def execute(
        self,
        verdict: SafetyVerdict,
        *,
        tracer: PipelineTracer | None = None,
    ) -> ExecutionResult:
        if verdict.status == "VETOED":
            return ExecutionResult(
                success=False,
                current_pose=list(self.current_pose),
                estop_active=self.estop_active,
                active_scenario=self.active_scenario,
                message=f"🛑 VETOED by Safety Guardian: {verdict.reason}",
            )

        plan: MotionPlan = verdict.approved_plan
        sent: list[str] = []
        notes: list[str] = []

        try:
            for step in plan.steps:
                if step.action == ActionType.NOOP:
                    if step.note:
                        notes.append(step.note)
                    continue

                if step.action == ActionType.ESTOP:
                    frame = encode_torque(False)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.estop_active = True
                    self.active_scenario = "ESTOP"
                    notes.append("E-STOP engaged: servo torque disabled.")

                elif step.action == ActionType.TORQUE_ON:
                    frame = encode_torque(True)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.estop_active = False
                    if self.active_scenario == "ESTOP":
                        self.active_scenario = "Standard"
                    notes.append("Servo torque re-enabled.")

                elif step.action == ActionType.READ_POSE:
                    pose = self.transport.read_pose()
                    if pose is not None:
                        self.current_pose = pose
                        notes.append(f"Current 6-DOF pose: {pose}")
                    else:
                        notes.append(f"Pose read timed out; last known pose: {self.current_pose}")

                elif step.action == ActionType.HOME:
                    frame = encode_home()
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.current_pose = [90, 90, 90, 90, 90, 180]
                    notes.append("Moved to factory home pose [90, 90, 90, 90, 90, 180].")

                elif step.action == ActionType.NAMED_POSE and step.pose_name:
                    p = NAMED_POSES[step.pose_name.lower()]
                    angles, ms = list(p[:6]), p[6]
                    frame = encode_servo6(angles, ms)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.current_pose = angles
                    notes.append(f"Moved to '{step.pose_name}' {angles} ({ms}ms).")

                elif step.action == ActionType.MOVE_SERVO and step.servo_id and step.angle is not None:
                    frame = encode_servo(step.servo_id, step.angle)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.current_pose[step.servo_id - 1] = step.angle
                    notes.append(f"Servo {step.servo_id} -> {step.angle}°.")

                elif step.action == ActionType.MOVE_ALL and step.angles:
                    frame = encode_servo6(step.angles, step.duration_ms)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.current_pose = list(step.angles)
                    notes.append(f"Joints -> {step.angles} ({step.duration_ms}ms).")

                elif step.action == ActionType.RGB and step.rgb_color:
                    frame = encode_rgb(step.rgb_color)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.last_rgb = step.rgb_color
                    notes.append(f"RGB LED -> {step.rgb_color}.")

                elif step.action == ActionType.GRIP and step.grip_state:
                    angle = 30 if step.grip_state == "open" else 145
                    frame = encode_servo(6, angle)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.current_pose[5] = angle
                    notes.append(f"Gripper {step.grip_state} ({angle}°).")

                elif step.action == ActionType.WAVE:
                    # Smooth friendly wave sequence using wrist/pan servos
                    seq = [
                        ([90, 120, 40, 40, 90, 40], 600),
                        ([115, 120, 40, 60, 120, 40], 350),
                        ([65, 120, 40, 60, 60, 40], 350),
                        ([115, 120, 40, 60, 120, 40], 350),
                        ([90, 135, 20, 25, 90, 30], 600),
                    ]
                    for angles, ms in seq:
                        frame = encode_servo6(angles, ms)
                        self.transport.send_frame(frame)
                        sent.append(frame)
                        self.current_pose = list(angles)
                        time.sleep(ms / 1000.0 * 0.65)
                    notes.append("Executed friendly wave gesture.")

                elif step.action == ActionType.NOD:
                    base = list(self.current_pose)
                    up = [base[0], base[1], min(180, base[2] + 15), min(180, base[3] + 15), base[4], base[5]]
                    down = [base[0], base[1], max(0, base[2] - 12), max(0, base[3] - 12), base[4], base[5]]
                    for angles in (up, down, base):
                        frame = encode_servo6(angles, 350)
                        self.transport.send_frame(frame)
                        sent.append(frame)
                        self.current_pose = list(angles)
                        time.sleep(0.28)
                    notes.append("Executed nod gesture.")

                elif step.action == ActionType.SHAKE_HAND:
                    pan = max(20, min(160, self.current_pose[0]))
                    seq = [
                        ([pan, 66, 52, 62, 90, 52], 650),
                        ([pan, 62, 64, 72, 90, 74], 320),
                        ([pan, 70, 44, 52, 90, 74], 320),
                        ([pan, 62, 64, 72, 90, 74], 320),
                        ([pan, 70, 44, 52, 90, 62], 320),
                        ([pan, 118, 28, 48, 90, 35], 650),
                    ]
                    for angles, ms in seq:
                        frame = encode_servo6(angles, ms)
                        self.transport.send_frame(frame)
                        sent.append(frame)
                        self.current_pose = list(angles)
                        time.sleep(ms / 1000.0 * 0.65)
                    notes.append("Executed friendly paw handshake.")

                elif step.action == ActionType.INSPECT:
                    pan = max(20, min(160, self.current_pose[0]))
                    grip = self.current_pose[5]
                    # Lean forward & pitch steeply downward (< -60° below horizon) + curious head-tilt
                    seq = [
                        ([pan, 80, 14, 16, 90, grip], 650),
                        ([pan, 80, 14, 16, 114, grip], 420),
                        ([pan, 80, 14, 16, 68, grip], 480),
                        ([pan, 108, 22, 34, 90, grip], 550),
                    ]
                    for angles, ms in seq:
                        frame = encode_servo6(angles, ms)
                        self.transport.send_frame(frame)
                        sent.append(frame)
                        self.current_pose = list(angles)
                        time.sleep(ms / 1000.0 * 0.65)
                    notes.append("Leaned in and inspected object/hand with curious head-tilt.")

                elif step.action == ActionType.HOLD_OBJECT:
                    pan = max(20, min(160, self.current_pose[0]))
                    # Open wide -> reach forward & down -> gentle close -> proud upright hold
                    seq = [
                        ([pan, 74, 30, 36, 90, 22], 650),
                        ([pan, 74, 30, 36, 90, 128], 550),
                        ([pan, 112, 36, 54, 90, 128], 700),
                    ]
                    for angles, ms in seq:
                        frame = encode_servo6(angles, ms)
                        self.transport.send_frame(frame)
                        sent.append(frame)
                        self.current_pose = list(angles)
                        time.sleep(ms / 1000.0 * 0.72)
                    notes.append("Reached out, gently grasped object, and lifted into proud hold.")

                elif step.action == ActionType.DROP_OBJECT:
                    pan = max(20, min(160, self.current_pose[0]))
                    seq = [
                        ([pan, 78, 24, 30, 90, 128], 650),
                        ([pan, 78, 24, 30, 90, 28], 450),
                        ([pan, 118, 28, 48, 90, 35], 650),
                    ]
                    for angles, ms in seq:
                        frame = encode_servo6(angles, ms)
                        self.transport.send_frame(frame)
                        sent.append(frame)
                        self.current_pose = list(angles)
                        time.sleep(ms / 1000.0 * 0.65)
                    notes.append("Gently released held object and returned to sitting pose.")

                elif step.action == ActionType.ACTION_GROUP and step.action_group_id is not None:
                    frame = encode_action_group(step.action_group_id)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    notes.append(f"Triggered pre-created action group #{step.action_group_id}.")

                elif step.action == ActionType.SCENARIO and step.scenario:
                    en = True if step.enabled is None else step.enabled
                    frame = encode_scenario(step.scenario, enabled=en)
                    self.transport.send_frame(frame)
                    sent.append(frame)
                    self.active_scenario = step.scenario if en else "Standard"
                    notes.append(f"Scenario '{step.scenario}' set to {'ON' if en else 'OFF'}.")

                elif step.action == ActionType.CALIBRATE_MID:
                    frame = encode_calibrate_mid(step.servo_id)
                    self.transport.send_frame(frame, expect_reply=True, timeout_s=1.0)
                    sent.append(frame)
                    notes.append(f"Sent midpoint calibration offset ({step.servo_id or 'all'}).")

                if step.wait_after_ms > 0:
                    time.sleep(step.wait_after_ms / 1000.0)

        except Exception as e:
            if tracer is not None:
                tracer.add_stage(
                    stage="L4_ACTUATOR_EXECUTOR",
                    status="ERROR",
                    input_data={"frames_attempted": len(sent)},
                    transformation="TCP:6000 execution failed",
                    output_data={"error": str(e)},
                )
            return ExecutionResult(
                success=False,
                frames_sent=sent,
                current_pose=list(self.current_pose),
                estop_active=self.estop_active,
                active_scenario=self.active_scenario,
                message=f"❌ Hardware transport error: {e}",
            )

        if tracer is not None:
            tracer.add_stage(
                stage="L4_ACTUATOR_EXECUTOR",
                status="OK",
                input_data={"steps": len(plan.steps)},
                transformation="Executed approved Yahboom TCP:6000 frames",
                output_data={"frames_sent": sent, "pose": self.current_pose},
            )

        prefix = "⚠️ (Clamped) " if verdict.status == "CLAMPED" else "✅ "
        extra = f" | Adjustments: {'; '.join(verdict.violations)}" if verdict.violations else ""
        return ExecutionResult(
            success=True,
            frames_sent=sent,
            current_pose=list(self.current_pose),
            estop_active=self.estop_active,
            active_scenario=self.active_scenario,
            message=prefix + (" ".join(notes) if notes else plan.intent_summary) + extra,
        )
