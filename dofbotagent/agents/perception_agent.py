"""
Agent 1 (L1): Perception & Local Facial Recognition Agent.
Pulls live MJPEG frames from the DOFBOT camera (`http://<host>:6500/video_feed`),
runs local YuNet detection + SFace 128-D recognition, selects the target face
(matching a specific enrolled name if requested, otherwise largest face),
and emits a structured `VisionState` for the L2 Motion Planner.
"""
from typing import Optional
import numpy as np

from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.models import FaceDetection, VisionState
from dofbotagent.infrastructure.camera_stream import RobotCameraStream
from dofbotagent.infrastructure.face_recognizer import LocalFaceRecognizer


class PerceptionAgent:
    """L1 Vision & Identity Perception Agent."""

    def __init__(
        self,
        config: DofbotConfig,
        camera: RobotCameraStream,
        recognizer: LocalFaceRecognizer,
    ):
        self.config = config
        self.camera = camera
        self.recognizer = recognizer
        self.last_state: VisionState = VisionState(
            backend=recognizer.backend_name,
            enrolled_identities=recognizer.enrolled_names(),
        )

    def analyze_frame(
        self,
        frame: np.ndarray,
        *,
        target_name: Optional[str] = None,
        detect_humans: bool = True,
        tracer: Optional[PipelineTracer] = None,
    ) -> VisionState:
        """Run local face detection + identity recognition (plus HOG human cue when no face seen)."""
        h, w = frame.shape[:2]
        faces = self.recognizer.detect_and_recognize(frame)
        target = self._select_target(faces, target_name=target_name)

        humans = self.recognizer.detect_humans(frame) if detect_humans else []
        target_human = humans[0] if humans else None

        if target is not None:
            err_x = round((w / 2.0) - target.cx, 1)
            err_y = round((h / 2.0) - target.cy, 1)
            note = f"Locked onto face '{target.identity}' (sim={target.similarity:.2f})"
        elif target_human is not None:
            err_x = round((w / 2.0) - target_human.head_cx, 1)
            err_y = round((h / 2.0) - target_human.head_cy, 1)
            wave_note = " [WAVING]" if target_human.is_waving else ""
            note = f"YOLO11-pose human{wave_note} (conf={target_human.confidence:.2f}) -> aiming at head"
        else:
            err_x = 0.0
            err_y = 0.0
            note = f"No match for '{target_name}'" if target_name else "No human/face in frame"

        state = VisionState(
            stream_connected=True,
            frame_width=w,
            frame_height=h,
            fps=self.camera.fps,
            backend=self.recognizer.backend_name,
            device=self.recognizer.device_name,
            faces=faces,
            humans=humans,
            target_face=target,
            target_human=target_human,
            error_x_px=err_x,
            error_y_px=err_y,
            enrolled_identities=self.recognizer.enrolled_names(),
            note=note,
        )
        self.last_state = state

        if tracer is not None:
            tracer.add_stage(
                stage="L1_PERCEPTION_AGENT",
                status="OK",
                input_data={"frame": f"{w}x{h}", "target_filter": target_name or "any"},
                transformation=f"Local face+human recognition ({self.recognizer.backend_name}+HOG)",
                output_data={
                    "faces_detected": len(faces),
                    "humans_detected": len(humans),
                    "target_identity": target.identity if target else ("human_cue" if target_human else None),
                    "err_px": [err_x, err_y],
                },
            )
        return state

    def perceive_live(
        self,
        *,
        target_name: Optional[str] = None,
        tracer: Optional[PipelineTracer] = None,
    ) -> tuple[VisionState, Optional[np.ndarray]]:
        """Pull latest frame from robot MJPEG stream and produce `VisionState`."""
        frame = self.camera.get_latest_frame()
        if frame is None:
            frame = self.camera.grab_single_frame(timeout_s=2.5)
        if frame is None:
            state = VisionState(
                stream_connected=False,
                fps=0.0,
                backend=self.recognizer.backend_name,
                enrolled_identities=self.recognizer.enrolled_names(),
                note=f"Camera stream unavailable ({self.camera.last_error or self.config.video_feed_url})",
            )
            self.last_state = state
            if tracer is not None:
                tracer.add_stage(
                    stage="L1_PERCEPTION_AGENT",
                    status="NO_FRAME",
                    input_data={"source": str(self.camera.source)},
                    transformation="Failed to fetch MJPEG frame from robot",
                    output_data={"error": state.note},
                )
            return state, None

        return self.analyze_frame(frame, target_name=target_name, tracer=tracer), frame

    def enroll_live(self, name: str, frame: Optional[np.ndarray] = None) -> tuple[bool, str]:
        """Enroll a person's face from a provided frame or the live DOFBOT camera stream."""
        if frame is None:
            frame = self.camera.get_latest_frame() or self.camera.grab_single_frame(timeout_s=3.5)
        if frame is None:
            return False, (
                f"Cannot enroll '{name}': unable to grab a frame from {self.camera.source}. "
                f"Ensure YahboomArm.py is running on the DOFBOT."
            )
        ok, msg = self.recognizer.enroll_from_frame(name, frame)
        self.last_state.enrolled_identities = self.recognizer.enrolled_names()
        return ok, msg

    @staticmethod
    def _select_target(
        faces: list[FaceDetection],
        target_name: Optional[str] = None,
    ) -> Optional[FaceDetection]:
        if not faces:
            return None
        if target_name:
            wanted = target_name.strip().lower()
            matching = [f for f in faces if f.is_known and f.identity.lower() == wanted]
            if matching:
                return max(matching, key=lambda f: f.w * f.h)
            return None
        # Prefer known faces if any exist; otherwise track the largest face
        known = [f for f in faces if f.is_known]
        pool = known if known else faces
        return max(pool, key=lambda f: f.w * f.h)
