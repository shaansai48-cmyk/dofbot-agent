"""
Automated test suite for standalone `dofbot-agent`:
- Yahboom TCP:6000 protocol encoding & decoding
- L3 Safety Guardian guardrails (joint clamping, anti-slam speed floor, LLM step cap, E-STOP lockout)
- Visual Servoing PID kinematics, manual nudges, and multi-elevation human search sweep
- L1->L2->L3->L4 Multi-Agent Orchestrator end-to-end with PipelineTracer
- HTTP MJPEG Camera Stream extraction (mock local HTTP server)
- Local Vision Recognizer initialization (GPU CUDA when available, clean fallback in CI) & HUD overlay
- Universal Plugin adapter & command router
"""
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

os.environ["DOFBOT_DISABLE_TRACE_FILE"] = "1"
os.environ["DOFBOT_QUIET_TRACE"] = "1"

from dofbotagent.agents.dog_behavior import DOG_GLANCE_SPOTS, DogBehaviorEngine, DogMood
from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.kinematics import VisualServoPID
from dofbotagent.domain.models import (
    ActionType,
    FaceDetection,
    HumanDetection,
    MotionPlan,
    MotionStep,
    ObjectDetection,
    VisionState,
)
from dofbotagent.domain.protocol import (
    decode_read_all,
    encode_home,
    encode_read_all,
    encode_rgb,
    encode_scenario,
    encode_servo,
    encode_servo6,
    encode_torque,
)
from dofbotagent.domain.visual_engine import (
    DynamicVisualController,
    VisualTargetObservation,
)
from dofbotagent.infrastructure.camera_stream import RobotCameraStream
from dofbotagent.infrastructure.face_recognizer import LocalFaceRecognizer
from dofbotagent.infrastructure.robot_client import SimulatedDofbotClient
from dofbotagent.infrastructure.voice_io import (
    DofbotSpeaker,
    DofbotVoiceAssistant,
    LocalWhisperSTT,
    SpeechResult,
    clean_text_for_speech,
    extract_wake_command,
    open_mic_stream,
)
from dofbotagent.plugin import create_dofbot_agent


class TestYahboomProtocol(unittest.TestCase):
    def test_encode_and_decode_pose(self):
        self.assertEqual(encode_home(), "$07020009#")
        self.assertEqual(encode_read_all(), "$0304060d#")
        frame = encode_servo6([90, 135, 20, 25, 90, 30], 800)
        self.assertTrue(frame.startswith("$0524060901350200250900300800"))
        self.assertTrue(frame.endswith("#"))

        sim = SimulatedDofbotClient(initial_pose=[90, 135, 20, 25, 90, 30])
        self.assertEqual(sim.read_pose(), [90, 135, 20, 25, 90, 30])
        self.assertEqual(decode_read_all("$032006090135020025090030ff#"), [90, 135, 20, 25, 90, 30])

    def test_encode_servo_rgb_torque_scenario(self):
        self.assertTrue(encode_servo(1, 120).startswith("$040701120"))
        self.assertTrue(encode_rgb("green").startswith("$0C0402"))
        self.assertTrue(encode_torque(False).startswith("$09030"))
        self.assertTrue(encode_torque(True).startswith("$09031"))
        self.assertTrue(encode_scenario("face_follow", True).startswith("$0F051"))
        self.assertTrue(encode_scenario("color_track_red", True).startswith("$100401"))


class TestSafetyGuardrails(unittest.TestCase):
    def setUp(self):
        self.cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        self.sim = SimulatedDofbotClient(initial_pose=[90, 90, 90, 90, 90, 90])
        self.orch = DofbotMultiAgentOrchestrator(config=self.cfg, transport=self.sim)

    def tearDown(self):
        self.orch.shutdown()

    def test_clamps_out_of_bounds_angle_and_fast_duration(self):
        plan = MotionPlan(
            intent_summary="Unsafe fast move",
            steps=[
                MotionStep(
                    action=ActionType.MOVE_ALL,
                    angles=[250, 90, 90, 90, 260, 90],
                    duration_ms=50,
                )
            ],
        )
        verdict = self.orch.safety.review(plan, current_pose=[90, 90, 90, 90, 90, 90], estop_active=False)
        self.assertEqual(verdict.status, "CLAMPED")
        step = verdict.approved_plan.steps[0]
        self.assertEqual(step.angles[0], 180)
        self.assertEqual(step.angles[4], 260)
        self.assertGreaterEqual(step.duration_ms, 500)

    def test_vetoes_runaway_llm_plan(self):
        plan = MotionPlan(
            intent_summary="Runaway",
            planner_source="llm:test",
            steps=[MotionStep(action=ActionType.RGB, rgb_color="green") for _ in range(10)],
        )
        verdict = self.orch.safety.review(plan, current_pose=[90, 90, 90, 90, 90, 90], estop_active=False)
        self.assertEqual(verdict.status, "VETOED")
        self.assertIn("EXCESSIVE_LLM_STEPS", verdict.violations)

    def test_estop_vetoes_motion_until_torque_restored(self):
        self.assertTrue(self.orch.execute_text("/estop").success)
        self.assertTrue(self.orch.executor.estop_active)

        res_blocked = self.orch.execute_text("/servo 1 120")
        self.assertFalse(res_blocked.success)
        self.assertIn("VETOED", res_blocked.message)

        self.assertTrue(self.orch.execute_text("/torque on").success)
        self.assertFalse(self.orch.executor.estop_active)

        res_ok = self.orch.execute_text("/servo 1 120")
        self.assertTrue(res_ok.success)
        self.assertEqual(self.sim.pose[0], 120)


class TestVisualServoPIDAndTracking(unittest.TestCase):
    def test_pid_nudge_and_search_waypoints(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        pid = VisualServoPID(cfg)
        start = pid.reset()
        self.assertEqual(start, [90, 120, 38, 47, 90, 30])

        joints, moved, ex, ey = pid.update(120, 100, 640, 480)
        self.assertTrue(moved)
        self.assertGreater(ex, 0)
        self.assertGreater(ey, 0)
        self.assertGreater(joints[0], 90)
        self.assertGreater(joints[2] + joints[3], 85)

        _, moved_center, _, _ = pid.update(320, 240, 640, 480)
        self.assertFalse(moved_center)

        nudged = pid.nudge(delta_pan=15.0, delta_tilt=25.0)
        self.assertGreater(nudged[0], joints[0])
        wp1 = pid.next_search_waypoint()
        wp2 = pid.next_search_waypoint()
        self.assertNotEqual(wp1, wp2)
        self.assertGreaterEqual(wp1[2] + wp1[3], 90)

    def test_human_search_sweep_and_manual_nudge(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        sim = SimulatedDofbotClient(initial_pose=[90, 120, 38, 47, 90, 30])
        orch = DofbotMultiAgentOrchestrator(config=cfg, transport=sim)
        try:
            res = orch.nudge_pan_tilt(delta_pan=12.0, delta_tilt=20.0)
            self.assertTrue(res.success)
            self.assertGreater(sim.pose[0], 90)
            self.assertGreater(sim.pose[2] + sim.pose[3], 85)

            orch.search_active = True
            orch._last_seen_human_ts = 0.0
            orch._last_search_step_ts = 0.0
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            vstate, sweep_res = orch.tracking_tick(frame=blank)
            self.assertEqual(len(vstate.faces), 0)
            self.assertIsNotNone(sweep_res)
            self.assertTrue(sweep_res.success)
            self.assertGreaterEqual(sim.pose[2] + sim.pose[3], 90)
            self.assertEqual(LocalFaceRecognizer.hit_test_button(560, 355), "up")
            self.assertEqual(LocalFaceRecognizer.hit_test_button(50, 450), "find")
        finally:
            orch.shutdown()

    def test_orchestrator_tracking_tick_sends_servo_command(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        sim = SimulatedDofbotClient(initial_pose=[90, 135, 22, 22, 90, 30])
        orch = DofbotMultiAgentOrchestrator(config=cfg, transport=sim)
        try:
            face = FaceDetection(
                x=80, y=60, w=120, h=120, cx=140.0, cy=120.0,
                confidence=0.95, identity="owner", similarity=0.62, is_known=True,
            )
            vstate = VisionState(
                stream_connected=True,
                frame_width=640,
                frame_height=480,
                faces=[face],
                target_face=face,
            )
            plan = orch.planner.plan_visual_tracking_step(vstate)
            self.assertEqual(len(plan.steps), 1)
            verdict = orch.safety.review(plan, current_pose=sim.pose, estop_active=False)
            res = orch.executor.execute(verdict)
            self.assertTrue(res.success)
            self.assertGreater(sim.pose[0], 90)
        finally:
            orch.shutdown()


class TestMJPEGCameraStreamAndRecognizer(unittest.TestCase):
    def test_mjpeg_http_stream_grabber(self):
        test_img = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(test_img, (160, 120), 40, (0, 255, 0), -1)
        ok, enc = cv2.imencode(".jpg", test_img)
        self.assertTrue(ok)
        jpg = enc.tobytes()

        class MockMJPEGHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                for _ in range(5):
                    try:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                    except Exception:
                        break

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), MockMJPEGHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            cam = RobotCameraStream(source=f"http://127.0.0.1:{port}/video_feed")
            frame = cam.grab_single_frame(timeout_s=3.0)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (240, 320, 3))
        finally:
            server.shutdown()
            server.server_close()

    def test_recognizer_initializes_and_renders_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = DofbotConfig(dry_run=True, face_db_path=os.path.join(tmp, "db.json"))
            rec = LocalFaceRecognizer(cfg)
            self.assertNotEqual(rec.backend_name, "uninitialized")
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            faces = rec.detect_and_recognize(blank)
            humans = rec.detect_humans(blank)
            self.assertEqual(faces, [])
            self.assertEqual(humans, [])
            hud = LocalFaceRecognizer.draw_overlay(
                blank, faces, None, humans=humans, fps=30.0, tracking_active=True, gpu_label="CUDA"
            )
            self.assertEqual(hud.shape, blank.shape)


class TestDynamicVisualEngine(unittest.TestCase):
    def test_hysteresis_deadband_prevents_center_hunting(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        ctrl = DynamicVisualController(cfg)
        ctrl.sync_pose([90, 120, 38, 47, 90, 30])

        # Center face -> enters hysteresis lock
        t = 100.0
        obs_center = VisualTargetObservation(kind="face", label="owner", cx=325.0, cy=242.0, w=110, h=110)
        calc0 = ctrl.compute(obs_center, now=t)
        self.assertFalse(calc0.should_move)
        self.assertTrue(calc0.is_locked)
        self.assertEqual(calc0.reason, "locked_in_deadband")

        # Jitter +/-22px around center (outside enter=32 only if unsmoothed, well inside exit=60)
        for i, jitter_x in enumerate((342.0, 298.0, 345.0, 296.0, 340.0, 300.0)):
            t += 0.3
            c = ctrl.compute(
                VisualTargetObservation(kind="face", label="owner", cx=jitter_x, cy=238.0, w=110, h=110),
                now=t,
            )
            self.assertFalse(c.should_move, f"Step {i} should remain locked without micro-twitching")
            self.assertTrue(c.is_locked)

        # Genuine large movement outside exit threshold -> smoothly unlocks and pans right
        t += 0.3
        c_far = ctrl.compute(
            VisualTargetObservation(kind="face", label="owner", cx=520.0, cy=240.0, w=110, h=110),
            now=t,
        )
        self.assertTrue(c_far.should_move)
        self.assertFalse(c_far.is_locked)
        self.assertLess(c_far.delta_pan_deg, 0.0)
        self.assertLess(c_far.recommended_joints[0], 90)

        # Stale MJPEG frame arriving right after move -> suppressed by move-settle window
        c_stale = ctrl.compute(
            VisualTargetObservation(kind="face", label="owner", cx=515.0, cy=240.0, w=110, h=110),
            now=t + 0.12,
        )
        self.assertFalse(c_stale.should_move)
        self.assertEqual(c_stale.reason, "settling_after_move")

    def test_distance_adaptive_gain_and_follow_object_in_find_mode(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        ctrl_close = DynamicVisualController(cfg)
        ctrl_far = DynamicVisualController(cfg)
        ctrl_close.sync_pose([90, 120, 38, 47, 90, 30])
        ctrl_far.sync_pose([90, 120, 38, 47, 90, 30])

        c_close = ctrl_close.compute(
            VisualTargetObservation(kind="face", label="owner", cx=180.0, cy=240.0, w=230, h=230),
            now=10.0,
        )
        c_far = ctrl_far.compute(
            VisualTargetObservation(kind="face", label="owner", cx=180.0, cy=240.0, w=50, h=50),
            now=10.0,
        )
        self.assertLess(c_close.adaptive_gain_x, c_far.adaptive_gain_x)

        # Find mode: recognized object triggers immediate next camera movement toward the object
        sim = SimulatedDofbotClient(initial_pose=[90, 114, 45, 60, 90, 30])
        orch = DofbotMultiAgentOrchestrator(config=cfg, transport=sim)
        try:
            orch.search_active = True
            orch.planner.sync_tracking_pose(sim.pose)
            cup = ObjectDetection(
                x=70, y=140, w=80, h=90, cx=110.0, cy=185.0, confidence=0.88, label="cup", class_id=41, source="yolo"
            )
            vstate = VisionState(
                stream_connected=True,
                frame_width=640,
                frame_height=480,
                objects=[cup],
                target_object=cup,
                active_target_kind="object",
            )
            plan = orch.planner.plan_visual_tracking_step(
                vstate,
                allow_object_cue=True,
                from_search=True,
                current_pose=sim.pose,
                now=50.0,
            )
            self.assertEqual(len(plan.steps), 1)
            self.assertIn("cup", plan.intent_summary)
            verdict = orch.safety.review(plan, current_pose=sim.pose, estop_active=False)
            res = orch.executor.execute(verdict)
            self.assertTrue(res.success)
            self.assertGreater(sim.pose[0], 90)  # panned left toward cup at cx=110
        finally:
            orch.shutdown()

    def test_motion_saliency_detector_catches_room_movement(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = DofbotConfig(dry_run=True, use_gpu=False, face_db_path=os.path.join(tmp, "db.json"))
            rec = LocalFaceRecognizer(cfg)
            f1 = np.zeros((480, 640, 3), dtype=np.uint8)
            f2 = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(f2, (420, 120), (560, 320), (240, 240, 240), -1)

            objs1, score1 = rec.detect_objects(f1, include_motion=True)
            self.assertEqual(score1, 0.0)
            objs2, score2 = rec.detect_objects(f2, include_motion=True)
            self.assertGreater(score2, 5.0)
            self.assertTrue(any(o.source == "motion" for o in objs2))


class TestDogModeBehavior(unittest.TestCase):
    def test_dog_mode_lifecycle_object_head_tilt_and_happy_greet(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        sim = SimulatedDofbotClient(initial_pose=[90, 90, 90, 90, 90, 90])
        orch = DofbotMultiAgentOrchestrator(config=cfg, transport=sim)
        try:
            # Verify deterministic parser & HUD button
            self.assertEqual(LocalFaceRecognizer.hit_test_button(595, 450), "dog")
            dog_plan = orch.planner.plan_from_text("act like a dog", current_pose=sim.pose)
            self.assertEqual(dog_plan.steps[0].action, ActionType.DOG_START)

            dog = DogBehaviorEngine(cfg, orch.visual_engine, seed=42)
            t = 200.0
            init_plan = dog.reset(now=t)
            v_init = orch.safety.review(init_plan, current_pose=sim.pose, estop_active=False)
            self.assertEqual(v_init.status, "APPROVED")
            orch.executor.execute(v_init)
            self.assertEqual(sim.pose, [90, 118, 28, 48, 90, 35])

            # Verify Dog Mode glance spots include deep downward sniff (>90° from vertical, pitch < -50°)
            min_pitch = min((s2 + s3 + s4 - 180) for _, s2, s3, s4, _, _, _ in DOG_GLANCE_SPOTS)
            self.assertLessEqual(min_pitch, -50)

            # 1. Empty room after dwell -> organic sitting-dog room glance
            t += 5.0
            empty_vs = VisionState(stream_connected=True, frame_width=640, frame_height=480)
            glance_plan = dog.tick(empty_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(glance_plan)
            v_gl = orch.safety.review(glance_plan, current_pose=sim.pose, estop_active=False)
            self.assertNotEqual(v_gl.status, "VETOED")
            orch.executor.execute(v_gl)
            self.assertEqual(dog.mood, DogMood.SITTING_SCAN)

            # 2. Centered interesting object -> curious dog head-tilt on wrist roll (S5 != 90)!
            t += 3.0
            bottle = ObjectDetection(
                x=295, y=200, w=50, h=80, cx=320.0, cy=240.0, confidence=0.91, label="bottle", class_id=39, source="yolo"
            )
            obj_vs = VisionState(
                stream_connected=True,
                frame_width=640,
                frame_height=480,
                objects=[bottle],
                target_object=bottle,
                active_target_kind="object",
            )
            tilt_plan = dog.tick(obj_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(tilt_plan)
            self.assertEqual(dog.mood, DogMood.HEAD_TILT)
            v_tilt = orch.safety.review(tilt_plan, current_pose=sim.pose, estop_active=False)
            self.assertNotEqual(v_tilt.status, "VETOED")
            orch.executor.execute(v_tilt)
            self.assertNotEqual(sim.pose[4], 90)  # S5 tilted inquisitively!

            # After hold duration, dog straightens head back to S5=90
            t += 2.0
            level_plan = dog.tick(obj_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(level_plan)
            orch.executor.execute(orch.safety.review(level_plan, current_pose=sim.pose, estop_active=False))
            self.assertEqual(sim.pose[4], 90)

            # 3. Known enrolled human appears -> joyful happy greeting (green LED + wiggle)
            t += 2.0
            owner_face = FaceDetection(
                x=260, y=180, w=120, h=120, cx=320.0, cy=240.0,
                confidence=0.96, identity="owner", similarity=0.68, is_known=True,
            )
            human_vs = VisionState(
                stream_connected=True,
                frame_width=640,
                frame_height=480,
                faces=[owner_face],
                target_face=owner_face,
                active_target_kind="face",
            )
            greet_plan = dog.tick(human_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(greet_plan)
            self.assertEqual(dog.mood, DogMood.HAPPY_GREET)
            v_gr = orch.safety.review(greet_plan, current_pose=sim.pose, estop_active=False)
            self.assertNotEqual(v_gr.status, "VETOED")
            res_gr = orch.executor.execute(v_gr)
            self.assertTrue(res_gr.success)
            self.assertEqual(orch.executor.last_rgb, "green")

            # 4. Quiet room for >35s -> settles into calm resting watch, then perks up on movement
            t += 40.0
            rest_plan = dog.tick(empty_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(rest_plan)
            self.assertEqual(dog.mood, DogMood.RELAXED_REST)
            orch.executor.execute(orch.safety.review(rest_plan, current_pose=sim.pose, estop_active=False))

            t += 3.0
            motion_vs = VisionState(stream_connected=True, frame_width=640, frame_height=480, motion_score=6.5)
            perk_plan = dog.tick(motion_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(perk_plan)
            self.assertEqual(dog.mood, DogMood.SITTING_SCAN)
        finally:
            orch.shutdown()

    def test_deep_downward_range_handshake_inspect_and_hold_object(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False, voice_tts_backend="none")
        sim = SimulatedDofbotClient(initial_pose=[90, 118, 28, 48, 90, 35])
        orch = DofbotMultiAgentOrchestrator(config=cfg, transport=sim)
        try:
            # 1. DynamicVisualController tracks deep downward (>90° from vertical, pitch < -35° below horizon)
            ctrl = DynamicVisualController(cfg)
            ctrl.sync_pose([90, 118, 28, 48, 90, 35])
            t = 10.0
            for _ in range(12):
                ctrl.compute(
                    VisualTargetObservation(kind="object", label="ball", cx=320.0, cy=455.0, w=60, h=60),
                    now=t,
                )
                t += 1.2
            j = ctrl.current_joints()
            pitch_from_horizon = j[1] + j[2] + j[3] - 180
            self.assertLess(pitch_from_horizon, -35)
            self.assertLess(j[1], 95)

            # 2. Granular closed-loop handshake: align -> approach (13° steps) -> soft_contact (S6=82°) -> shake -> release
            dog = DogBehaviorEngine(cfg, orch.visual_engine, seed=7)
            t = 500.0
            orch.executor.execute(orch.safety.review(dog.reset(now=t), current_pose=sim.pose, estop_active=False))
            t += 2.0
            stages_seen: list[str] = []
            shoulders_seen: list[int] = []
            for step_i in range(12):
                # First tick hand is off-center left -> triggers align; then centered -> granular approach & shake
                hcx = 200.0 if step_i == 0 else 320.0
                hcy = 340.0 if step_i == 0 else 255.0
                hum_hand = HumanDetection(
                    x=140, y=80, w=280, h=380, head_cx=320.0, head_cy=120.0,
                    confidence=0.92, hand_extended=True, hand_cx=hcx, hand_cy=hcy, hand_scale=0.35,
                )
                hand_vs = VisionState(
                    stream_connected=True, frame_width=640, frame_height=480,
                    humans=[hum_hand], target_human=hum_hand, active_target_kind="human",
                )
                plan = dog.tick(hand_vs, current_pose=sim.pose, now=t)
                if plan is not None:
                    stages_seen.append(dog._reach_stage)
                    v = orch.safety.review(plan, current_pose=sim.pose, estop_active=False)
                    self.assertNotEqual(v.status, "VETOED")
                    self.assertTrue(orch.executor.execute(v).success)
                    shoulders_seen.append(sim.pose[1])
                t += 1.2
                if dog._reach_mode == "none" and len(stages_seen) >= 5:
                    break
            # Verify granular shoulder descent (multiple reviewed steps, not 1 blind jump) + soft grip + clean release
            self.assertGreaterEqual(len(stages_seen), 6)
            self.assertIn("shake_pump", stages_seen)
            self.assertEqual(dog._reach_mode, "none")
            self.assertLess(min(shoulders_seen), 80)

            # 3. Granular closed-loop hold for a USER-HELD object (`is_held_by_hand=True`)!
            t += 4.0
            obj_stages: list[str] = []
            grips_seen: list[int] = []
            for step_i in range(12):
                # Simulates object getting slightly larger as arm smoothly approaches it
                sz = 120 + step_i * 18
                phone = ObjectDetection(
                    x=320 - sz // 2, y=250 - sz // 2, w=sz, h=sz, cx=320.0, cy=250.0,
                    confidence=0.88, label="cell phone", class_id=67, source="yolo",
                    is_held_by_hand=True,
                )
                hum_holding = HumanDetection(
                    x=160, y=60, w=300, h=400, head_cx=320.0, head_cy=110.0,
                    confidence=0.90, hand_extended=True, hand_cx=320.0, hand_cy=260.0,
                )
                obj_vs = VisionState(
                    stream_connected=True, frame_width=640, frame_height=480,
                    humans=[hum_holding], target_human=hum_holding,
                    objects=[phone], target_object=phone, active_target_kind="object",
                )
                plan = dog.tick(obj_vs, current_pose=sim.pose, now=t)
                if plan is not None:
                    obj_stages.append(dog._reach_stage)
                    v = orch.safety.review(plan, current_pose=sim.pose, estop_active=False)
                    self.assertNotEqual(v.status, "VETOED")
                    orch.executor.execute(v)
                    grips_seen.append(sim.pose[5])
                t += 1.2
                if dog.holding_object:
                    break

            self.assertTrue(dog.holding_object)
            self.assertEqual(dog.held_object_label, "cell phone")
            self.assertEqual(dog.mood, DogMood.HOLDING_OBJECT)
            # Verified 2-stage gentle grasp: open wide (22) -> soft contact (92) -> secure hold (128)!
            self.assertIn(22, grips_seen)
            self.assertIn(92, grips_seen)
            self.assertEqual(sim.pose[5], 128)

            # Subsequent empty-room glance MUST keep gripper closed (s6 == 128) so object isn't dropped!
            t += 6.0
            empty_vs = VisionState(stream_connected=True, frame_width=640, frame_height=480)
            gl_plan = dog.tick(empty_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(gl_plan)
            orch.executor.execute(orch.safety.review(gl_plan, current_pose=sim.pose, estop_active=False))
            self.assertEqual(sim.pose[5], 128)

            # Direct /drop releases held object cleanly
            res_drop = orch.execute_text("/drop")
            self.assertTrue(res_drop.success)
            dog.mark_released()
            self.assertFalse(orch.dog_behavior.holding_object)

            # 4. Abort gracefully when user withdraws hand mid-approach
            t += 20.0
            hum_brief = HumanDetection(
                x=140, y=80, w=280, h=380, head_cx=320.0, head_cy=120.0,
                confidence=0.92, hand_extended=True, hand_cx=320.0, hand_cy=260.0,
            )
            p_start = dog.tick(
                VisionState(stream_connected=True, frame_width=640, frame_height=480, humans=[hum_brief], target_human=hum_brief),
                current_pose=sim.pose,
                now=t,
            )
            self.assertIsNotNone(p_start)
            self.assertEqual(dog._reach_mode, "hand")
            orch.executor.execute(orch.safety.review(p_start, current_pose=sim.pose, estop_active=False))
            # User withdraws hand -> after >2.2s Dofbot aborts cleanly back to sitting!
            t += 3.0
            p_abort = dog.tick(empty_vs, current_pose=sim.pose, now=t)
            self.assertIsNotNone(p_abort)
            self.assertEqual(dog._reach_mode, "none")
            self.assertEqual(dog.mood, DogMood.SITTING_SCAN)
        finally:
            orch.shutdown()


class TestDofbotVoiceAssistant(unittest.TestCase):
    def test_wake_word_dofbot_variants_and_followup_window(self):
        self.assertEqual(extract_wake_command("Hey Dofbot, shake hands"), (True, "shake hands"))
        self.assertEqual(extract_wake_command("dof bot go into dog mode"), (True, "go into dog mode"))
        self.assertEqual(extract_wake_command("Doffbot! hold this"), (True, "hold this"))
        self.assertEqual(extract_wake_command("Hey Dofbot"), (True, ""))
        self.assertEqual(extract_wake_command("just talking in the room"), (False, ""))
        self.assertEqual(extract_wake_command("emergency stop"), (True, "/estop"))

        cleaned = clean_text_for_speech("✅ Joints -> [90, 118, 28, 48, 90, 35] (650ms). Shake done!")
        self.assertNotIn("[90,", cleaned)
        self.assertIn("Shake done!", cleaned)

        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False, voice_tts_backend="none")
        executed: list[str] = []
        va = DofbotVoiceAssistant(
            cfg,
            on_command=lambda cmd: (executed.append(cmd) or f"OK:{cmd}"),
            on_log=lambda _m: None,
            speaker=DofbotSpeaker(cfg),
        )
        # Unrelated speech ignored
        self.assertIsNone(va.handle_transcript("nice weather today", now=10.0))
        self.assertEqual(executed, [])

        # Wake word opens 8s active window
        ack = va.handle_transcript("Hey Dofbot", now=12.0)
        self.assertIsNotNone(ack)
        self.assertIn("Dofbot", ack)

        # Follow-up within 8s executes without repeating wake word!
        rep = va.handle_transcript("shake hands", now=15.0)
        self.assertEqual(rep, "OK:shake hands")
        self.assertEqual(executed, ["shake hands"])

        # CommandRouter handles ANSI escape sequences, punctuation, greetings, name, /mic, /translate, and "say hi"
        plugin = create_dofbot_agent(config=cfg)
        try:
            self.assertIn("Dofbot", plugin.handle_message("\x1b[Awhat is your name?"))
            self.assertIn("Dofbot", plugin.handle_message("hi"))
            say_out = plugin.handle_message("say hi")
            self.assertTrue("hi" in say_out.lower() or "speaker" in say_out.lower())
            self.assertIn("robot", plugin.handle_message("/mic robot"))
            self.assertEqual(plugin.orchestrator.config.voice_mic_source, "robot")
            self.assertIn("transcribe", plugin.handle_message("/translate off"))
            self.assertEqual(plugin.orchestrator.config.voice_task, "transcribe")
            self.assertIn("translate", plugin.handle_message("/translate on"))
            self.assertEqual(plugin.orchestrator.config.voice_task, "translate")
        finally:
            plugin.orchestrator.shutdown()

    def test_robot_http_audio_stream_and_multilingual_translation_metadata(self):
        # Verify `.en` model automatically resolves to multilingual when task='translate'
        cfg_en = DofbotConfig(dry_run=True, voice_whisper_model="tiny.en", voice_task="translate")
        stt = LocalWhisperSTT(cfg_en)
        self.assertEqual(stt.model_name, "tiny")

        # Verify SpeechResult from non-English GPU translation routes cleanly through wake word
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False, voice_tts_backend="none")
        logs: list[str] = []
        cmds: list[str] = []
        va = DofbotVoiceAssistant(
            cfg,
            on_command=lambda c: (cmds.append(c) or f"EXECUTED:{c}"),
            on_log=logs.append,
            speaker=DofbotSpeaker(cfg),
        )
        va.active_mic_label = "robot-http(192.168.50.76:6501)"
        sr = SpeechResult(
            text="Hey Dofbot, shake hands",
            detected_language="de",
            language_prob=0.96,
            task="translate",
            inference_ms=112.4,
            device="cuda (float16)",
        )
        rep = va.handle_transcript(sr.text, speech_result=sr, now=50.0)
        self.assertEqual(rep, "EXECUTED:shake hands")
        self.assertEqual(cmds, ["shake hands"])
        self.assertTrue(any("DE->EN" in line for line in logs))

        # Mock Jetson HTTP PCM audio relay (`scripts/jetson_mic_server.py`)
        pcm_payload = (np.arange(1600, dtype="<i2")).tobytes()

        class MockMicHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/audio_feed":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    for _ in range(4):
                        try:
                            self.wfile.write(pcm_payload)
                            self.wfile.flush()
                        except Exception:
                            break
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), MockMicHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cfg_mic = DofbotConfig(host="127.0.0.1", voice_audio_port=port, voice_mic_source="robot")
            stream, desc = open_mic_stream(cfg_mic)
            self.assertIsNotNone(stream, desc)
            assert stream is not None
            try:
                self.assertIn("robot-http", desc)
                chunk = stream.read_exact(3200)
                self.assertEqual(chunk, pcm_payload)
            finally:
                stream.close()
        finally:
            srv.shutdown()
            srv.server_close()


class TestStandalonePlugin(unittest.TestCase):
    def test_plugin_interface_and_typo_handling(self):
        cfg = DofbotConfig(dry_run=True, enable_llm_planner=False, use_gpu=False)
        plugin = create_dofbot_agent(config=cfg)
        try:
            self.assertEqual(plugin.agent_id, "dofbotagent")
            self.assertIn("DRY-RUN", plugin.health_status()["ticker_line"])
            self.assertIn("90, 90, 90, 90, 90, 180", plugin.handle_message("/home"))
            self.assertIn("blue", plugin.handle_message("/rgb blue"))
            self.assertIn("Did you mean /status", plugin.handle_message("/staus"))
            self.assertIn("Usage: `/move", plugin.handle_message("move"))
        finally:
            plugin.orchestrator.shutdown()


if __name__ == "__main__":
    unittest.main()
