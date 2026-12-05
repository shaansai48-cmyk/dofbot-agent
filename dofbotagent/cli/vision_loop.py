#!/usr/bin/env python3
"""
Real-Time Camera Stream + Local Facial Recognition (YuNet + SFace) + Autonomous Human Search
+ Interactive Pan/Tilt GUI (`dofbot-vision`).

Pulls live MJPEG video from the DOFBOT (`http://<host>:6500/video_feed`), runs local face
detection, 128-D SFace identity recognition, and HOG human detection on your laptop, and drives:
    L1 PerceptionAgent -> L2 Visual Servo / Search Planner -> L3 Safety Guardian -> L4 TCP:6000 Executor

Controls inside the video window:
  - Click the on-screen `<` `>` `^` `v` arrows (NOT OpenCV's top zoom toolbar!) or press Arrow keys / WASD
  - Click anywhere on the video frame to pan/tilt toward that spot
  - Click [FIND] or press `f`: Autonomous multi-elevation sweep (tilts UP for sofa/standing!) to find a human
  - Click [TRACK] or press `t`: Toggle PID face/human tracking
  - Click [ENROLL] or press `e`: Enroll visible face under a name
  - Click [WAVE] or press `v`: Friendly wave
  - Click [HOME] or press `h`: Home pose
  - Click [E-STOP] or press `Space`: Emergency torque off (press `r` to restore torque)
  - Press `q`: Quit
"""
import argparse
import queue
import sys
import threading
import time

import cv2

from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.application.command_router import DofbotCommandRouter
from dofbotagent.config import DofbotConfig
from dofbotagent.infrastructure.camera_stream import RobotCameraStream
from dofbotagent.infrastructure.face_recognizer import LocalFaceRecognizer

WINDOW_NAME = "Gemina DOFBOT Vision & Facial Recognition"

# Linux X11/Qt/GTK keycodes from cv2.waitKeyEx()
ARROW_LEFT_KEYS = {81, 65361, 2424832}
ARROW_UP_KEYS = {82, 65362, 2490368}
ARROW_RIGHT_KEYS = {83, 65363, 2555904}
ARROW_DOWN_KEYS = {84, 65364, 2621440}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DOFBOT Live Camera, Local Facial Recognition & Human Search UI")
    p.add_argument("--host", default=None, help="DOFBOT IP address (default: 192.168.50.76)")
    p.add_argument("--video-port", type=int, default=None, help="DOFBOT MJPEG port (default: 6500)")
    p.add_argument("--tcp-port", type=int, default=None, help="DOFBOT TCP control port (default: 6000)")
    p.add_argument("--source", default=None, help="Override video source (URL, webcam index e.g. '0', or file)")
    p.add_argument("--track", action="store_true", help="Start smooth damped face/human tracking immediately")
    p.add_argument("--find", "--search", dest="find", action="store_true", help="Start smooth room sweep that follows recognized faces, humans, or objects")
    p.add_argument("--find-object", default=None, help="Search for and smoothly follow a specific object label (e.g. 'cup', 'bottle', 'cell phone')")
    p.add_argument("--dog", action="store_true", help="Start sitting Dog Mode (looks around at humans & things with curious head-tilts)")
    p.add_argument("--voice", action="store_true", help="Enable mic listening (wake name 'Dofbot') + GPU live speech translation + speaker replies")
    p.add_argument("--mic-source", choices=["auto", "local", "robot"], default=None, help="Mic source: 'auto', 'local' (laptop), or 'robot' (Jetson USB camera mic)")
    p.add_argument("--mic-device", default=None, help="Specific PipeWire node ID/name or ALSA device")
    p.add_argument("--whisper-model", default=None, help="Whisper model for GPU STT/translation (default: small)")
    p.add_argument("--task", choices=["translate", "transcribe"], default=None, help="Speech task: 'translate' (any language -> English) or 'transcribe'")
    p.add_argument("--no-wake-word", action="store_true", help="Listen without requiring wake name 'Dofbot'")
    p.add_argument("--no-search", action="store_true", help="Disable auto search sweep when --track has no face in view")
    p.add_argument("--target", default=None, help="Track only a specific enrolled person name (e.g. 'owner')")
    p.add_argument("--greet", action="store_true", help="Trigger green RGB + nod when a known face is recognized")
    p.add_argument("--dry-run", action="store_true", help="Simulate DOFBOT arm commands without network hardware")
    p.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window (logs to terminal)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = DofbotConfig.from_env()
    if args.host:
        cfg.host = args.host
    if args.video_port:
        cfg.video_port = args.video_port
    if args.tcp_port:
        cfg.tcp_port = args.tcp_port
    if args.dry_run:
        cfg.dry_run = True
    if args.mic_source:
        cfg.voice_mic_source = args.mic_source
    if args.mic_device:
        cfg.voice_mic_device = args.mic_device
    if args.whisper_model:
        cfg.voice_whisper_model = args.whisper_model
    if args.task:
        cfg.voice_task = args.task
    if args.no_wake_word:
        cfg.voice_require_wake_word = False
    if args.voice:
        cfg.voice_enabled = True
    cfg.enable_llm_planner = False

    source: str | int = cfg.video_feed_url
    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source

    camera = RobotCameraStream(source=source, connect_timeout_s=cfg.connect_timeout_s)
    orch = DofbotMultiAgentOrchestrator(config=cfg, camera=camera)
    router = DofbotCommandRouter(orch)
    orch.tracking_target_name = args.target.lower() if args.target else None
    orch.find_object_label = args.find_object.lower() if args.find_object else None
    orch.greet_on_recognize = args.greet

    tracking_enabled = args.track or args.find or bool(args.find_object)
    orch.search_active = (args.find or bool(args.find_object) or (args.track and not args.no_search)) and not args.dog
    if args.dog:
        tracking_enabled = False

    print(f"📷 Connecting to camera stream: {source}")
    print(f"🧠 Local Vision: {orch.recognizer.backend_name} | Enrolled: {orch.recognizer.enrolled_names()}")
    print(f"🤖 Robot control: {'SIMULATOR (dry-run)' if cfg.dry_run else f'{cfg.host}:{cfg.tcp_port}'}")
    print("🎮 Controls: Arrows/WASD | [f] Find [t] Track [g] Dog [p] Shake Paw [x] Inspect [o] Hold/Drop [m] Voice [v] Wave [h] Home [Space] E-Stop [q] Quit")

    camera.start()

    # Ensure hardware servo torque is ON (in case an earlier session pressed E-STOP) and sync live pose
    try:
        print("🔧", orch.initialize_hardware())
    except Exception as e:
        print(f"[WARN] Hardware init failed: {e}")

    if args.voice:
        _ok, vmsg = orch.start_voice_mode(on_command=router.execute_text)
        print("🎙️", vmsg)

    # Start in requested posture
    if args.dog:
        print(orch.start_dog_mode(start_background_worker=False))
    elif args.find or args.find_object:
        orch.execute_text("/look_up")
        orch.planner.sync_tracking_pose(orch.executor.current_pose)
        orch.planner.pid.reset_search()
        orch._was_searching_last_tick = True
    elif tracking_enabled:
        orch.execute_text("/track_ready")
        orch.planner.sync_tracking_pose(orch.executor.current_pose)

    click_events: queue.Queue[tuple[int, int]] = queue.Queue()

    if not args.headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

        def _on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                click_events.put((x, y))

        cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    last_track_ts = 0.0
    last_log_ts = 0.0
    pan_step = 12.0
    tilt_step = 18.0

    def _do_action(action_name: str, current_frame=None) -> None:
        nonlocal tracking_enabled
        if action_name == "left":
            print(orch.nudge_pan_tilt(delta_pan=+pan_step).message)
        elif action_name == "right":
            print(orch.nudge_pan_tilt(delta_pan=-pan_step).message)
        elif action_name == "up":
            print(orch.nudge_pan_tilt(delta_tilt=+tilt_step).message)
        elif action_name == "down":
            print(orch.nudge_pan_tilt(delta_tilt=-tilt_step).message)
        elif action_name == "find":
            orch.dog_active = False
            orch.dog_behavior.stop()
            orch.search_active = not orch.search_active
            if orch.search_active:
                tracking_enabled = True
                orch._last_seen_target_ts = 0.0
                orch._last_seen_human_ts = 0.0
                orch._last_search_step_ts = 0.0
                orch._was_searching_last_tick = True
                orch.planner.pid.reset_search()
            print(f"[UI] Find & Follow -> {'ON' if orch.search_active else 'OFF'}")
        elif action_name == "track":
            orch.dog_active = False
            orch.dog_behavior.stop()
            tracking_enabled = not tracking_enabled
            if not tracking_enabled:
                orch.search_active = False
            else:
                orch.planner.sync_tracking_pose(orch.executor.current_pose)
            print(f"[UI] Smooth Tracking -> {'ON' if tracking_enabled else 'OFF'}")
        elif action_name == "dog":
            if orch.dog_active:
                print(orch.stop_dog_mode())
            else:
                tracking_enabled = False
                orch.search_active = False
                print(orch.start_dog_mode(start_background_worker=False))
        elif action_name == "enroll" and current_frame is not None:
            try:
                name = input("Enter name to enroll from current frame: ").strip()
            except EOFError:
                name = ""
            if name:
                ok, msg = orch.perception.enroll_live(name, frame=current_frame)
                print(f"[ENROLL] {'OK' if ok else 'ERR'}: {msg}")
        elif action_name == "wave":
            print(orch.execute_text("/wave").message)
        elif action_name == "home":
            tracking_enabled = False
            orch.search_active = False
            orch.dog_active = False
            orch.dog_behavior.stop()
            print(orch.execute_text("/home").message)
            orch.planner.sync_tracking_pose(orch.executor.current_pose)
        elif action_name == "estop":
            if orch.executor.estop_active:
                print(orch.execute_text("/torque on").message)
            else:
                tracking_enabled = False
                orch.search_active = False
                orch.dog_active = False
                orch.dog_behavior.stop()
                print(orch.execute_text("/estop").message)
        elif action_name == "torque_on":
            print(orch.execute_text("/torque on").message)

    try:
        while True:
            frame = camera.get_latest_frame(max_age_s=2.0)
            if frame is None:
                now = time.monotonic()
                if now - last_log_ts > 2.5:
                    print(f"[Waiting for frames from {source}...] {camera.last_error}")
                    last_log_ts = now
                if not args.headless:
                    key = cv2.waitKeyEx(50)
                    if (key & 0xFF) == ord("q"):
                        break
                else:
                    time.sleep(0.1)
                continue

            # Process any mouse clicks on the HUD buttons or video area
            while not click_events.empty():
                cx, cy = click_events.get_nowait()
                btn = LocalFaceRecognizer.hit_test_button(cx, cy)
                if btn is not None:
                    _do_action(btn, current_frame=frame)
                elif 36 < cy < 415:
                    # Optical FOV click-to-look: accurately steer camera toward clicked spot
                    err_x = 320.0 - cx
                    err_y = 240.0 - cy
                    d_pan = max(-24.0, min(24.0, (err_x / 640.0) * cfg.camera_hfov_deg * 0.85))
                    d_tilt = max(-30.0, min(30.0, (err_y / 480.0) * cfg.camera_vfov_deg * 0.95))
                    print(orch.nudge_pan_tilt(delta_pan=d_pan, delta_tilt=d_tilt, duration_ms=420).message)

            now = time.monotonic()
            should_actuate = (tracking_enabled or orch.search_active or orch.dog_active) and (
                now - last_track_ts >= cfg.track_interval_s
            )

            if should_actuate:
                vstate, res = orch.tracking_tick(frame=frame, target_name=orch.tracking_target_name)
                last_track_ts = now
                if res is not None and (
                    args.headless
                    or not res.success
                    or "Search sweep" in res.message
                    or "Recognized" in res.message
                    or "Dog Mode" in res.message
                ):
                    print(f"[AUTO] {res.message}")
            else:
                vstate = orch.perception.analyze_frame(
                    frame,
                    target_name=orch.tracking_target_name,
                    target_object_label=orch.find_object_label,
                    detect_humans=True,
                    detect_objects=(orch.search_active or orch.dog_active or bool(orch.find_object_label)),
                    camera_moving=orch.visual_engine.is_settling(),
                )

            if args.headless:
                if now - last_log_ts >= 1.5:
                    names = [f"{f.identity}({f.similarity:.2f})" for f in vstate.faces]
                    objs = [o.label for o in vstate.objects[:3]]
                    mode_str = (
                        f"dog={orch.dog_behavior.mood.value}"
                        if orch.dog_active
                        else f"search={'ON' if orch.search_active else 'OFF'}"
                    )
                    print(
                        f"[VISION] FPS={camera.fps:.1f} faces={names} humans={len(vstate.humans)} "
                        f"objects={objs} {mode_str} pose={orch.executor.current_pose}"
                    )
                    last_log_ts = now
                time.sleep(0.03)
                continue

            is_locked = bool(orch.planner.last_visual_calc and orch.planner.last_visual_calc.is_locked)
            overlay = LocalFaceRecognizer.draw_overlay(
                frame,
                vstate.faces,
                vstate.target_face,
                humans=vstate.humans,
                objects=vstate.objects,
                target_object=vstate.target_object,
                fps=camera.fps,
                tracking_active=tracking_enabled,
                search_active=orch.search_active,
                dog_active=orch.dog_active,
                dog_mood=orch.dog_behavior.hud_mood_label() if orch.dog_active else "",
                is_locked=is_locked and (tracking_enabled or orch.dog_active),
                target_name=orch.find_object_label or orch.tracking_target_name,
                pose=orch.executor.current_pose,
                estop_active=orch.executor.estop_active,
                gpu_label="CUDA" if "cuda" in orch.recognizer.backend_name else "CPU",
            )
            cv2.imshow(WINDOW_NAME, overlay)
            key = cv2.waitKeyEx(15)
            if key == -1:
                continue
            low_key = key & 0xFF
            if low_key == ord("q"):
                break
            elif low_key == ord("i"):
                snap = frame.copy()
                print(f"[VLM] Asking local {cfg.vlm_model} on RTX 3080 Ti to describe scene...")
                threading.Thread(
                    target=lambda f=snap: print(orch.describe_live_scene(frame=f)),
                    daemon=True,
                ).start()
            elif key in ARROW_LEFT_KEYS or low_key == ord("a"):
                _do_action("left")
            elif key in ARROW_RIGHT_KEYS or low_key == ord("d"):
                _do_action("right")
            elif key in ARROW_UP_KEYS or low_key == ord("w"):
                _do_action("up")
            elif key in ARROW_DOWN_KEYS or low_key == ord("s"):
                _do_action("down")
            elif low_key == ord("f"):
                _do_action("find")
            elif low_key == ord("t"):
                _do_action("track")
            elif low_key == ord("g"):
                _do_action("dog")
            elif low_key == ord("p"):
                print(orch.execute_text("/shake").message)
            elif low_key == ord("x"):
                print(orch.execute_text("/inspect").message)
            elif low_key == ord("o"):
                cmd = "/drop" if orch.dog_behavior.holding_object else "/hold"
                print(orch.execute_text(cmd).message)
            elif low_key == ord("m"):
                if orch.voice_assistant is not None and orch.voice_assistant.is_running:
                    print(orch.stop_voice_mode())
                else:
                    _ok, vmsg = orch.start_voice_mode(on_command=router.execute_text)
                    print(vmsg)
            elif low_key == ord("e"):
                _do_action("enroll", current_frame=frame)
            elif low_key == ord("v"):
                _do_action("wave")
            elif low_key == ord("h"):
                _do_action("home")
            elif low_key == ord(" "):
                _do_action("estop")
            elif low_key == ord("r"):
                _do_action("torque_on")
    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        orch.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
