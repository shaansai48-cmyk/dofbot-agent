"""
Agent 1 (L1): Perception & Local Facial Recognition Agent.
Pulls live MJPEG frames from the DOFBOT camera (`http://<host>:6500/video_feed`),
runs local YuNet detection + SFace 128-D recognition, selects the target face
(matching a specific enrolled name if requested, otherwise largest face),
and emits a structured `VisionState` for the L2 Motion Planner.
"""

import numpy as np

from dofbotagent.config import DofbotConfig
from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.domain.models import FaceDetection, ObjectDetection, VisionState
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
        target_name: str | None = None,
        target_object_label: str | None = None,
        detect_humans: bool = True,
        detect_objects: bool = True,
        camera_moving: bool = False,
        tracer: PipelineTracer | None = None,
    ) -> VisionState:
        """Run local face, human pose, and object/motion recognition on a BGR frame."""
        h, w = frame.shape[:2]
        faces = self.recognizer.detect_and_recognize(frame)
        target = self._select_target(faces, target_name=target_name)

        humans = self.recognizer.detect_humans(frame) if detect_humans else []
        target_human = humans[0] if humans else None

        objects: list[ObjectDetection] = []
        motion_score = 0.0
        if detect_objects:
            objects, motion_score = self.recognizer.detect_objects(
                frame,
                include_motion=True,
                camera_moving=camera_moving,
            )
            # Tag any recognized object currently held in/near a human's hand (for Dog Mode grasp!)
            if objects and humans:
                wrist_pts: list[tuple[float, float]] = []
                for hum in humans:
                    if hum.hand_extended and hum.hand_cx is not None and hum.hand_cy is not None:
                        wrist_pts.append((hum.hand_cx, hum.hand_cy))
                    elif len(hum.keypoints) >= 11:
                        for idx in (9, 10):
                            kx, ky, kc = hum.keypoints[idx]
                            if kc >= 0.38:
                                wrist_pts.append((kx, ky))
                for obj in objects:
                    if obj.source != "yolo":
                        continue
                    for wx, wy in wrist_pts:
                        # Inside expanded object bbox (+85px margin around wrist)
                        if (
                            (obj.x - 85) <= wx <= (obj.x + obj.w + 85)
                            and (obj.y - 85) <= wy <= (obj.y + obj.h + 85)
                        ):
                            obj.is_held_by_hand = True
                            break
        target_object = self._select_object_target(objects, label_filter=target_object_label)

        active_kind = "none"
        if target_object_label and target_object is not None:
            err_x = round((w / 2.0) - target_object.cx, 1)
            err_y = round((h / 2.0) - target_object.cy, 1)
            active_kind = "motion" if target_object.source == "motion" else "object"
            note = f"Locked onto object '{target_object.label}' (conf={target_object.confidence:.2f})"
        elif target is not None:
            err_x = round((w / 2.0) - target.cx, 1)
            err_y = round((h / 2.0) - target.cy, 1)
            active_kind = "face"
            note = f"Locked onto face '{target.identity}' (sim={target.similarity:.2f})"
        elif target_human is not None:
            err_x = round((w / 2.0) - target_human.head_cx, 1)
            err_y = round((h / 2.0) - target_human.head_cy, 1)
            active_kind = "human"
            wave_note = " [WAVING]" if target_human.is_waving else ""
            note = f"YOLO11-pose human{wave_note} (conf={target_human.confidence:.2f}) -> aiming at head"
        elif target_object is not None:
            err_x = round((w / 2.0) - target_object.cx, 1)
            err_y = round((h / 2.0) - target_object.cy, 1)
            active_kind = "motion" if target_object.source == "motion" else "object"
            note = f"Recognized object '{target_object.label}' (conf={target_object.confidence:.2f})"
        else:
            err_x = 0.0
            err_y = 0.0
            if target_object_label:
                note = f"No object matching '{target_object_label}'"
            else:
                note = f"No match for '{target_name}'" if target_name else "No human/face/object in frame"

        state = VisionState(
            stream_connected=True,
            frame_width=w,
            frame_height=h,
            fps=self.camera.fps,
            backend=self.recognizer.backend_name,
            device=self.recognizer.device_name,
            faces=faces,
            humans=humans,
            objects=objects,
            target_face=target,
            target_human=target_human,
            target_object=target_object,
            active_target_kind=active_kind,  # type: ignore[arg-type]
            motion_score=motion_score,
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
                input_data={"frame": f"{w}x{h}", "target_filter": target_object_label or target_name or "any"},
                transformation=f"Local face+human+object recognition ({self.recognizer.backend_name})",
                output_data={
                    "faces_detected": len(faces),
                    "humans_detected": len(humans),
                    "objects_detected": len(objects),
                    "active_target_kind": active_kind,
                    "err_px": [err_x, err_y],
                },
            )
        return state

    def perceive_live(
        self,
        *,
        target_name: str | None = None,
        target_object_label: str | None = None,
        camera_moving: bool = False,
        tracer: PipelineTracer | None = None,
    ) -> tuple[VisionState, np.ndarray | None]:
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

        return (
            self.analyze_frame(
                frame,
                target_name=target_name,
                target_object_label=target_object_label,
                camera_moving=camera_moving,
                tracer=tracer,
            ),
            frame,
        )

    def enroll_live(self, name: str, frame: np.ndarray | None = None) -> tuple[bool, str]:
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
        target_name: str | None = None,
    ) -> FaceDetection | None:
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

    @staticmethod
    def _select_object_target(
        objects: list[ObjectDetection],
        label_filter: str | None = None,
    ) -> ObjectDetection | None:
        if not objects:
            return None
        if label_filter:
            wanted = label_filter.strip().lower()
            matching = [o for o in objects if wanted in o.label.lower()]
            return matching[0] if matching else None
        # Prefer named YOLO objects over generic motion cues
        named = [o for o in objects if o.source == "yolo"]
        return named[0] if named else objects[0]
