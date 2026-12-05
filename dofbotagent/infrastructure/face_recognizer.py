"""
GPU-Accelerated Local Facial Recognition & Human Pose Perception Engine.
Runs locally on your RTX 3080 Ti (16 GB VRAM) with seamless CPU fallback:
- Human Pose & Seated Detection : YOLO11n-pose on PyTorch CUDA (`cuda:0`) -> 17 COCO keypoints,
                                  exact nose/eye/ear head targeting & wave gesture detection
                                  (falls back to MediaPipe Person ONNX if YOLO/CUDA unavailable)
- Face Detection + 5 Landmarks  : OpenCV YuNet ONNX (`cv2.FaceDetectorYN`)
- Face Identity Embeddings      : SFace 128-D ONNX on ONNX Runtime `CUDAExecutionProvider`
                                  (~0.8 ms/face on RTX 3080 Ti!) with cosine similarity matching
- Enrollment                    : Persistent JSON embedding database (`data/faces/embeddings.json`)
"""
import ctypes
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from dofbotagent.config import DofbotConfig
from dofbotagent.domain.models import FaceDetection, HumanDetection, ObjectDetection

# Clickable on-screen HUD buttons rendered inside the 640x480 OpenCV window
# Format: name -> (x1, y1, x2, y2, label)
HUD_BUTTONS: dict[str, tuple[int, int, int, int, str]] = {
    "up": (540, 340, 582, 376, "^"),
    "left": (494, 382, 536, 418, "<"),
    "down": (540, 382, 582, 418, "v"),
    "right": (586, 382, 628, 418, ">"),
    "find": (10, 434, 92, 468, "FIND"),
    "track": (98, 434, 186, 468, "TRACK"),
    "enroll": (192, 434, 286, 468, "ENROLL"),
    "wave": (292, 434, 372, 468, "WAVE"),
    "home": (378, 434, 458, 468, "HOME"),
    "estop": (464, 434, 558, 468, "E-STOP"),
    "dog": (564, 434, 632, 468, "DOG"),
}

# COCO 17-keypoint skeleton pairs for HUD visualization
COCO_SKELETON: list[tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),        # head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # upper body & arms
    (5, 11), (6, 12), (11, 12),            # torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
]

_CUDA_PRELOADED = False


def _preload_cuda_shared_libs() -> None:
    """Preload pip-bundled NVIDIA CUDA/cuDNN/cuRAND libs so ONNX Runtime CUDAExecutionProvider loads cleanly."""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return
    _CUDA_PRELOADED = True
    site_pkgs = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    if not site_pkgs.exists():
        return
    patterns = ("libcudart", "libcublas", "libcurand", "libcufft", "libcudnn", "libnvrtc", "libnvJitLink")
    for so_path in sorted(glob.glob(str(site_pkgs / "*" / "lib" / "*.so.*"))):
        if any(pat in so_path for pat in patterns):
            try:
                ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
            except Exception:
                pass


class LocalFaceRecognizer:
    """
    Hybrid GPU-accelerated perception engine:
    - YOLO11-pose (PyTorch CUDA) for human pose, seated detection & head/wave keypoints
    - YuNet + SFace (ONNX Runtime CUDA) for face detection & 128-D identity recognition
    """

    def __init__(self, config: DofbotConfig):
        self.config = config
        self.db_path = Path(config.face_db_path)

        self._detector = None
        self._recognizer = None
        self._sface_ort = None
        self._sface_input_name: str = ""
        self._yolo_pose = None
        self._yolo_obj = None
        self._person_net = None
        self._haar = None
        self._prev_motion_gray: np.ndarray | None = None

        self.device_name: str = "cpu"
        self.pose_backend: str = "none"
        self.face_backend: str = "none"
        self.object_backend: str = "motion-saliency"
        self.backend_name: str = "uninitialized"

        self._person_anchors = np.array(
            [
                [(gx + 0.5) / g, (gy + 0.5) / g]
                for g, mult in ((28, 2), (14, 2), (7, 6))
                for gy in range(g)
                for gx in range(g)
                for _ in range(mult)
            ],
            dtype=np.float32,
        )
        self._embeddings: dict[str, list[list[float]]] = {}

        self._init_models()
        self._load_db()

    def _init_models(self) -> None:
        if hasattr(cv2, "setLogLevel") and hasattr(cv2, "LOG_LEVEL_ERROR"):
            cv2.setLogLevel(cv2.LOG_LEVEL_ERROR)

        # 1. GPU YOLO11n-pose (PyTorch CUDA) for seated/standing human & 17-keypoint head tracking
        yolo_path = Path(self.config.yolo_pose_model_path)
        if yolo_path.exists():
            try:
                import torch
                from ultralytics import YOLO

                use_cuda = self.config.use_gpu and torch.cuda.is_available()
                self._yolo_pose = YOLO(str(yolo_path))
                if use_cuda:
                    self._yolo_pose.to("cuda:0")
                    self.device_name = f"cuda:0 ({torch.cuda.get_device_name(0)})"
                    self.pose_backend = "yolo11-pose-cuda"
                else:
                    self.device_name = "cpu"
                    self.pose_backend = "yolo11-pose-cpu"
            except Exception:
                self._yolo_pose = None

        # Fallback human detector: MediaPipe Person ONNX
        if self._yolo_pose is None:
            person_onnx = Path(self.config.person_model_path)
            if person_onnx.exists():
                self._person_net = cv2.dnn.readNetFromONNX(str(person_onnx))
                self.pose_backend = "mediapipe-person-cpu"

        # 1b. Optional GPU YOLO11n general object detector (79 non-person COCO things for Find/Dog mode)
        yolo_obj_path = Path(self.config.yolo_object_model_path)
        if yolo_obj_path.exists():
            try:
                import torch
                from ultralytics import YOLO

                use_cuda = self.config.use_gpu and torch.cuda.is_available()
                self._yolo_obj = YOLO(str(yolo_obj_path))
                if use_cuda:
                    self._yolo_obj.to("cuda:0")
                    self.object_backend = "yolo11-obj-cuda"
                else:
                    self.object_backend = "yolo11-obj-cpu"
            except Exception:
                self._yolo_obj = None
                self.object_backend = "motion-saliency"

        # 2. YuNet face detector + alignment helper
        yunet = Path(self.config.yunet_model_path)
        sface = Path(self.config.sface_model_path)

        if yunet.exists() and hasattr(cv2, "FaceDetectorYN"):
            self._detector = cv2.FaceDetectorYN.create(
                str(yunet),
                "",
                (self.config.frame_width, self.config.frame_height),
                score_threshold=self.config.face_score_threshold,
                nms_threshold=0.3,
                top_k=20,
            )
            if sface.exists() and hasattr(cv2, "FaceRecognizerSF"):
                # Keep OpenCV SFace instance for canonical 5-point alignCrop()
                self._recognizer = cv2.FaceRecognizerSF.create(str(sface), "")
                self.face_backend = "yunet+sface-cpu"

                # Upgrade SFace embedding inference to ONNX Runtime CUDA (~0.8 ms/face!)
                if self.config.use_gpu:
                    try:
                        _preload_cuda_shared_libs()
                        import onnxruntime as ort

                        opts = ort.SessionOptions()
                        opts.log_severity_level = 3
                        sess = ort.InferenceSession(
                            str(sface),
                            sess_options=opts,
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                        )
                        if "CUDAExecutionProvider" in sess.get_providers():
                            self._sface_ort = sess
                            self._sface_input_name = sess.get_inputs()[0].name
                            self.face_backend = "yunet+sface-cuda"
                    except Exception:
                        self._sface_ort = None
            else:
                self.face_backend = "yunet-detect-only"
        elif hasattr(cv2, "CascadeClassifier"):
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            if Path(cascade_path).exists():
                self._haar = cv2.CascadeClassifier(cascade_path)
            self.face_backend = "haar-fallback"
        else:
            self.face_backend = "no-face-model"

        self.backend_name = f"{self.face_backend}+{self.pose_backend}+{self.object_backend}"

    def _load_db(self) -> None:
        if not self.db_path.exists():
            self._embeddings = {}
            return
        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._embeddings = {
                    str(name): [list(map(float, vec)) for vec in vecs]
                    for name, vecs in data.items()
                    if isinstance(vecs, list)
                }
        except Exception:
            self._embeddings = {}

    def _save_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.db_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(self._embeddings, indent=2), encoding="utf-8")
        tmp.replace(self.db_path)

    def enrolled_names(self) -> list[str]:
        return sorted(self._embeddings.keys())

    def delete_identity(self, name: str) -> bool:
        key = name.strip().lower()
        if key in self._embeddings:
            del self._embeddings[key]
            self._save_db()
            return True
        return False

    def _detect_raw_yunet(self, frame: np.ndarray) -> np.ndarray:
        assert self._detector is not None
        h, w = frame.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(frame)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    def _extract_feature(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray | None:
        if self._recognizer is None:
            return None
        aligned = self._recognizer.alignCrop(frame, raw_face_row)
        # GPU path: ONNX Runtime CUDAExecutionProvider (~0.8 ms/face)
        if self._sface_ort is not None:
            blob = cv2.dnn.blobFromImage(aligned, scalefactor=1.0, size=(112, 112), mean=(0, 0, 0), swapRB=False)
            out = self._sface_ort.run(None, {self._sface_input_name: blob})[0]
            vec = np.asarray(out, dtype=np.float32).reshape(1, -1)
            norm = float(np.linalg.norm(vec))
            return (vec / norm) if norm > 1e-8 else vec
        # CPU fallback via OpenCV FaceRecognizerSF
        feat = self._recognizer.feature(aligned)
        vec = np.asarray(feat, dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-8 else vec

    def _match_embedding(self, feat: np.ndarray) -> tuple[str, float, bool]:
        if not self._embeddings:
            return "unknown", 0.0, False

        q = feat.flatten().astype(np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-8:
            q = q / q_norm

        best_name = "unknown"
        best_score = -1.0
        for name, samples in self._embeddings.items():
            for sample in samples:
                ref = np.asarray(sample, dtype=np.float32).flatten()
                r_norm = float(np.linalg.norm(ref))
                if r_norm > 1e-8:
                    ref = ref / r_norm
                score = float(np.dot(q, ref))
                if score > best_score:
                    best_score = score
                    best_name = name

        is_known = best_score >= self.config.face_similarity_threshold
        return (best_name if is_known else "unknown"), round(max(0.0, best_score), 3), is_known

    def detect_and_recognize(self, frame: np.ndarray) -> list[FaceDetection]:
        """Run local face detection + GPU SFace identity recognition on a BGR frame."""
        results: list[FaceDetection] = []
        if frame is None or frame.size == 0:
            return results

        if self._detector is not None:
            raw_faces = self._detect_raw_yunet(frame)
            for row in raw_faces:
                x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                conf = float(row[14])
                if w < 16 or h < 16:
                    continue
                identity, sim, is_known = "unknown", 0.0, False
                feat = self._extract_feature(frame, row)
                if feat is not None:
                    identity, sim, is_known = self._match_embedding(feat)
                results.append(
                    FaceDetection(
                        x=max(0, x),
                        y=max(0, y),
                        w=w,
                        h=h,
                        cx=round(x + w / 2.0, 1),
                        cy=round(y + h / 2.0, 1),
                        confidence=round(conf, 3),
                        identity=identity,
                        similarity=sim,
                        is_known=is_known,
                    )
                )
        elif self._haar is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = self._haar.detectMultiScale(gray, scaleFactor=1.25, minNeighbors=5, minSize=(24, 24))
            for (x, y, w, h) in boxes:
                results.append(
                    FaceDetection(
                        x=int(x),
                        y=int(y),
                        w=int(w),
                        h=int(h),
                        cx=round(x + w / 2.0, 1),
                        cy=round(y + h / 2.0, 1),
                        confidence=0.85,
                        identity="unknown",
                        similarity=0.0,
                        is_known=False,
                    )
                )

        results.sort(key=lambda d: d.w * d.h, reverse=True)
        return results

    def detect_humans(self, frame: np.ndarray, score_threshold: float = 0.42) -> list[HumanDetection]:
        """
        GPU YOLO11-pose human & skeleton detector (with MediaPipe ONNX fallback).
        Detects seated/sideways/standing humans and computes exact head aimpoint from
        nose/eye/ear/shoulder keypoints plus raised-hand waving detection.
        """
        if frame is None or frame.size == 0:
            return []

        if self._yolo_pose is not None:
            return self._detect_humans_yolo_pose(frame, score_threshold=score_threshold)
        if self._person_net is not None:
            return self._detect_humans_mediapipe(frame, score_threshold=0.50)
        return []

    def _detect_humans_yolo_pose(self, frame: np.ndarray, score_threshold: float) -> list[HumanDetection]:
        assert self._yolo_pose is not None
        device = 0 if self.pose_backend.endswith("cuda") else "cpu"
        preds = self._yolo_pose.predict(frame, device=device, conf=score_threshold, verbose=False)
        if not preds:
            return []
        res = preds[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        kpts_all = (
            res.keypoints.data.detach().cpu().numpy()
            if (res.keypoints is not None and res.keypoints.data is not None)
            else None
        )

        h, w = frame.shape[:2]
        humans: list[HumanDetection] = []
        for i in range(len(boxes_xyxy)):
            x1 = max(0, int(boxes_xyxy[i, 0]))
            y1 = max(0, int(boxes_xyxy[i, 1]))
            x2 = min(w, int(boxes_xyxy[i, 2]))
            y2 = min(h, int(boxes_xyxy[i, 3]))
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)

            kpts_list: list[tuple[float, float, float]] = []
            head_cx = round(x1 + bw * 0.5, 1)
            head_cy = round(y1 + bh * 0.18, 1)
            is_waving = False
            hand_extended = False
            hand_cx: float | None = None
            hand_cy: float | None = None
            hand_scale: float = 0.0

            if kpts_all is not None and i < len(kpts_all):
                kp = kpts_all[i]  # (17, 3) -> x, y, conf
                kpts_list = [(round(float(r[0]), 1), round(float(r[1]), 1), round(float(r[2]), 3)) for r in kp]
                # Use visible head keypoints (0=nose, 1=L-eye, 2=R-eye, 3=L-ear, 4=R-ear)
                head_pts = [kp[k, :2] for k in (0, 1, 2, 3, 4) if kp[k, 2] >= 0.35]
                if head_pts:
                    mean_pt = np.mean(head_pts, axis=0)
                    head_cx = round(float(mean_pt[0]), 1)
                    head_cy = round(float(mean_pt[1]), 1)
                else:
                    # If head is slightly above top of frame, infer head above shoulders (5, 6)
                    sh_pts = [kp[k, :2] for k in (5, 6) if kp[k, 2] >= 0.35]
                    if sh_pts:
                        sh = np.mean(sh_pts, axis=0)
                        head_cx = round(float(sh[0]), 1)
                        head_cy = round(max(0.0, float(sh[1]) - bh * 0.16), 1)

                # Wave detection: either wrist (9=L-wrist, 10=R-wrist) clearly above its shoulder (5, 6)
                for wrist_idx, sh_idx in ((9, 5), (10, 6)):
                    if kp[wrist_idx, 2] >= 0.45 and kp[sh_idx, 2] >= 0.40:
                        if kp[wrist_idx, 1] < kp[sh_idx, 1] - max(20.0, bh * 0.08):
                            is_waving = True

                # Outstretched hand detection (works both at full-body range AND close-up without shoulders!):
                if not is_waving:
                    best_hand: tuple[float, float, float, float] | None = None  # (score, wx, wy, scale)
                    for wrist_idx, elbow_idx, sh_idx in ((9, 7, 5), (10, 8, 6)):
                        w_conf = float(kp[wrist_idx, 2])
                        if w_conf < 0.40:
                            continue
                        wx, wy = float(kp[wrist_idx, 0]), float(kp[wrist_idx, 1])
                        in_frame_zone = (w * 0.08 <= wx <= w * 0.92) and (h * 0.22 <= wy <= h * 0.96)
                        if not in_frame_zone:
                            continue
                        sh_vis = float(kp[sh_idx, 2]) >= 0.35
                        el_vis = float(kp[elbow_idx, 2]) >= 0.35
                        if sh_vis:
                            sy = float(kp[sh_idx, 1])
                            if wy < sy - 12.0:
                                continue  # raised hand, not offered low/forward
                        # Estimate closeness scale from forearm length or bbox area
                        if el_vis:
                            forearm_px = float(
                                np.hypot(wx - float(kp[elbow_idx, 0]), wy - float(kp[elbow_idx, 1]))
                            )
                            scale = min(1.0, forearm_px / float(max(1, h)) * 1.8)
                        else:
                            scale = min(1.0, (bw * bh) / float(max(1, w * h)) * 1.4)
                        # Prefer wrists closer to center & lower half of camera view
                        center_bonus = 1.0 - min(1.0, abs(wx - w / 2.0) / (w * 0.6))
                        score = w_conf * (0.6 + 0.4 * center_bonus)
                        if best_hand is None or score > best_hand[0]:
                            best_hand = (score, wx, wy, scale)
                    if best_hand is not None:
                        hand_extended = True
                        hand_cx = round(best_hand[1], 1)
                        hand_cy = round(best_hand[2], 1)
                        hand_scale = round(best_hand[3], 3)

            humans.append(
                HumanDetection(
                    x=x1,
                    y=y1,
                    w=bw,
                    h=bh,
                    head_cx=head_cx,
                    head_cy=head_cy,
                    confidence=round(float(confs[i]), 3),
                    keypoints=kpts_list,
                    is_waving=is_waving,
                    hand_extended=hand_extended,
                    hand_cx=hand_cx,
                    hand_cy=hand_cy,
                    hand_scale=hand_scale,
                )
            )
        humans.sort(key=lambda d: d.w * d.h, reverse=True)
        return humans

    def _detect_humans_mediapipe(self, frame: np.ndarray, score_threshold: float) -> list[HumanDetection]:
        assert self._person_net is not None
        h, w = frame.shape[:2]
        in_size = 224
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        ratio = min(in_size / float(h), in_size / float(w))
        new_h, new_w = int(h * ratio), int(w * ratio)
        resized = cv2.resize(rgb, (new_w, new_h))
        pad_h, pad_w = in_size - new_h, in_size - new_w
        top, left = pad_h // 2, pad_w // 2
        padded = cv2.copyMakeBorder(
            resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]

        self._person_net.setInput(blob)
        outs = self._person_net.forward(self._person_net.getUnconnectedOutLayersNames())
        score_raw = next(o for o in outs if o.shape[-1] == 1)[0, :, 0].astype(np.float64)
        reg = next(o for o in outs if o.shape[-1] == 12)[0]

        scores = 1.0 / (1.0 + np.exp(-np.clip(score_raw, -60.0, 60.0)))
        mask = scores >= score_threshold
        if not np.any(mask):
            return []

        scale = float(max(w, h))
        pad_x = left / ratio
        pad_y = top / ratio

        sel_scores = scores[mask]
        sel_reg = reg[mask]
        sel_anc = self._person_anchors[mask]

        cxy = sel_reg[:, 0:2] / in_size + sel_anc
        wh = sel_reg[:, 2:4] / in_size
        xy1 = (cxy - wh / 2.0) * scale - np.array([pad_x, pad_y])
        xy2 = (cxy + wh / 2.0) * scale - np.array([pad_x, pad_y])

        boxes_xywh = [
            [float(xy1[i, 0]), float(xy1[i, 1]), float(xy2[i, 0] - xy1[i, 0]), float(xy2[i, 1] - xy1[i, 1])]
            for i in range(len(sel_scores))
        ]
        keep = cv2.dnn.NMSBoxes(boxes_xywh, sel_scores.tolist(), score_threshold, 0.3)
        if len(keep) == 0:
            return []

        humans: list[HumanDetection] = []
        for k in np.asarray(keep).flatten():
            x1 = max(0, int(xy1[k, 0]))
            y1 = max(0, int(xy1[k, 1]))
            x2 = min(w, int(xy2[k, 0]))
            y2 = min(h, int(xy2[k, 1]))
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            humans.append(
                HumanDetection(
                    x=x1,
                    y=y1,
                    w=bw,
                    h=bh,
                    head_cx=round(x1 + bw * 0.5, 1),
                    head_cy=round(y1 + bh * 0.30, 1),
                    confidence=round(float(sel_scores[k]), 3),
                )
            )
        humans.sort(key=lambda d: d.w * d.h, reverse=True)
        return humans

    def detect_objects(
        self,
        frame: np.ndarray,
        *,
        score_threshold: float | None = None,
        include_motion: bool = True,
        camera_moving: bool = False,
    ) -> tuple[list[ObjectDetection], float]:
        """
        Detect everyday objects (YOLO11n COCO, skipping 'person' handled by YOLO11-pose)
        plus zero-dependency frame-difference motion saliency for Dog Mode & Find-Object.
        Returns `(objects, motion_score)`.
        """
        if frame is None or frame.size == 0:
            return [], 0.0

        motion_det, motion_score = self._detect_motion_saliency(
            frame,
            suppress_box=camera_moving or not include_motion,
        )

        objects: list[ObjectDetection] = []
        if self._yolo_obj is not None:
            thresh = self.config.object_score_threshold if score_threshold is None else score_threshold
            objects = self._detect_objects_yolo(frame, score_threshold=thresh)

        if include_motion and motion_det is not None and not objects:
            objects.append(motion_det)

        return objects, motion_score

    def _detect_objects_yolo(self, frame: np.ndarray, score_threshold: float) -> list[ObjectDetection]:
        assert self._yolo_obj is not None
        device = 0 if self.object_backend.endswith("cuda") else "cpu"
        preds = self._yolo_obj.predict(frame, device=device, conf=score_threshold, verbose=False)
        if not preds:
            return []
        res = preds[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        names = res.names or {}
        boxes_xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)

        h, w = frame.shape[:2]
        objs: list[ObjectDetection] = []
        for i in range(len(boxes_xyxy)):
            cid = int(cls_ids[i])
            # Class 0 is COCO 'person' (already tracked with 17 keypoints by YOLO11-pose)
            if cid == 0:
                continue
            x1 = max(0, int(boxes_xyxy[i, 0]))
            y1 = max(0, int(boxes_xyxy[i, 1]))
            x2 = min(w, int(boxes_xyxy[i, 2]))
            y2 = min(h, int(boxes_xyxy[i, 3]))
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            if bw < 18 or bh < 18:
                continue
            label = str(names.get(cid, f"object_{cid}"))
            objs.append(
                ObjectDetection(
                    x=x1,
                    y=y1,
                    w=bw,
                    h=bh,
                    cx=round(x1 + bw / 2.0, 1),
                    cy=round(y1 + bh / 2.0, 1),
                    confidence=round(float(confs[i]), 3),
                    label=label,
                    class_id=cid,
                    source="yolo",
                )
            )
        # Prefer salient medium-large confident objects (not huge background walls/beds)
        objs.sort(key=lambda o: o.confidence * min(1.0, (o.w * o.h) / float(w * h) * 8.0), reverse=True)
        return objs

    def _detect_motion_saliency(
        self,
        frame: np.ndarray,
        *,
        suppress_box: bool = False,
    ) -> tuple[ObjectDetection | None, float]:
        """Lightweight motion-saliency cue so Dog Mode perks up on movement even without YOLO11n."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        prev = self._prev_motion_gray
        self._prev_motion_gray = gray
        if prev is None or prev.shape != gray.shape:
            return None, 0.0

        diff = cv2.absdiff(prev, gray)
        motion_score = round(float(np.mean(diff)), 2)
        if suppress_box or motion_score < 2.2:
            return None, motion_score

        _, thresh = cv2.threshold(diff, int(self.config.motion_saliency_threshold), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, motion_score

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < 45.0:
            return None, motion_score

        sx, sy, sw, sh = cv2.boundingRect(largest)
        scale_x, scale_y = w / 160.0, h / 120.0
        x = int(round(sx * scale_x))
        y = int(round(sy * scale_y))
        bw = max(20, int(round(sw * scale_x)))
        bh = max(20, int(round(sh * scale_y)))
        conf = round(min(0.95, max(0.35, area / 600.0)), 3)
        return (
            ObjectDetection(
                x=x,
                y=y,
                w=bw,
                h=bh,
                cx=round(x + bw / 2.0, 1),
                cy=round(y + bh / 2.0, 1),
                confidence=conf,
                label="movement",
                class_id=-1,
                source="motion",
            ),
            motion_score,
        )

    def enroll_from_frame(self, name: str, frame: np.ndarray) -> tuple[bool, str]:
        """Enroll the largest detected face in `frame` under `name`."""
        clean_name = name.strip().lower()
        if not clean_name:
            return False, "Name cannot be empty."
        if self._detector is None or self._recognizer is None:
            return False, f"Enrollment requires YuNet+SFace ONNX models (current backend: {self.backend_name})."

        raw_faces = self._detect_raw_yunet(frame)
        if len(raw_faces) == 0:
            return False, "No face detected in current frame — face the DOFBOT camera and try again."

        largest = max(raw_faces, key=lambda r: float(r[2]) * float(r[3]))
        feat = self._extract_feature(frame, largest)
        if feat is None:
            return False, "Could not extract facial embedding."

        vec = feat.flatten().astype(float).tolist()
        self._embeddings.setdefault(clean_name, []).append(vec)
        self._embeddings[clean_name] = self._embeddings[clean_name][-10:]
        self._save_db()

        x, y, w, h = max(0, int(largest[0])), max(0, int(largest[1])), int(largest[2]), int(largest[3])
        crop = frame[y : y + h, x : x + w]
        if crop.size > 0:
            cv2.imwrite(str(self.db_path.parent / f"{clean_name}_latest.jpg"), crop)

        count = len(self._embeddings[clean_name])
        return True, f"Enrolled '{clean_name}' ({count} sample(s) saved in {self.db_path.name})."

    @staticmethod
    def hit_test_button(px: int, py: int) -> str | None:
        """Return HUD button name if `(px, py)` falls inside a clickable on-screen button."""
        for name, (x1, y1, x2, y2, _) in HUD_BUTTONS.items():
            if x1 <= px <= x2 and y1 <= py <= y2:
                return name
        return None

    @staticmethod
    def draw_overlay(
        frame: np.ndarray,
        faces: list[FaceDetection],
        target_face: FaceDetection | None,
        *,
        humans: list[HumanDetection] | None = None,
        objects: list[ObjectDetection] | None = None,
        target_object: ObjectDetection | None = None,
        fps: float = 0.0,
        tracking_active: bool = False,
        search_active: bool = False,
        dog_active: bool = False,
        dog_mood: str = "",
        is_locked: bool = False,
        target_name: str | None = None,
        pose: list[int] | None = None,
        estop_active: bool = False,
        gpu_label: str = "",
    ) -> np.ndarray:
        """Render HUD overlay (YOLO11-pose skeletons, objects, face boxes, dog mood, clickable controls)."""
        vis = cv2.resize(frame, (640, 480)) if frame.shape[:2] != (480, 640) else frame.copy()
        h, w = vis.shape[:2]
        cx0, cy0 = w // 2, h // 2

        # Center crosshair + stability lock ring
        cross_color = (0, 235, 120) if is_locked else (180, 180, 180)
        cv2.line(vis, (cx0 - 14, cy0), (cx0 + 14, cy0), cross_color, 1)
        cv2.line(vis, (cx0, cy0 - 14), (cx0, cy0 + 14), cross_color, 1)
        if is_locked:
            cv2.circle(vis, (cx0, cy0), 28, (0, 220, 110), 1)

        # Draw recognized objects / salient movement ("things" for Find & Dog Mode)
        for obj in objects or []:
            is_obj_target = (
                target_object is not None
                and obj.x == target_object.x
                and obj.y == target_object.y
                and obj.label == target_object.label
            )
            obj_color = (0, 255, 160) if obj.is_held_by_hand else ((0, 200, 255) if obj.source == "motion" else (255, 190, 40))
            thick = 2 if (is_obj_target or obj.is_held_by_hand) else 1
            cv2.rectangle(vis, (obj.x, obj.y), (obj.x + obj.w, obj.y + obj.h), obj_color, thick)
            prefix = "[IN-HAND] " if obj.is_held_by_hand else ("[FOLLOW] " if is_obj_target else "")
            cv2.putText(
                vis,
                f"{prefix}{obj.label} ({obj.confidence:.2f})",
                (obj.x, max(48, obj.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                obj_color,
                1,
            )

        # Draw YOLO11-pose human skeletons & head aimpoints
        for hum in humans or []:
            box_color = (0, 255, 255) if hum.is_waving else (255, 80, 220)
            cv2.rectangle(vis, (hum.x, hum.y), (hum.x + hum.w, hum.y + hum.h), box_color, 2)
            if len(hum.keypoints) == 17:
                for a, b in COCO_SKELETON:
                    xa, ya, ca = hum.keypoints[a]
                    xb, yb, cb = hum.keypoints[b]
                    if ca >= 0.35 and cb >= 0.35:
                        cv2.line(vis, (int(xa), int(ya)), (int(xb), int(yb)), (255, 220, 80), 2)
                for kx, ky, kc in hum.keypoints:
                    if kc >= 0.35:
                        cv2.circle(vis, (int(kx), int(ky)), 3, (0, 255, 200), -1)
            cv2.circle(vis, (int(hum.head_cx), int(hum.head_cy)), 6, box_color, -1)
            if hum.hand_extended and hum.hand_cx is not None and hum.hand_cy is not None:
                cv2.circle(vis, (int(hum.hand_cx), int(hum.hand_cy)), 9, (255, 255, 0), 2)
                cv2.putText(
                    vis,
                    "HAND",
                    (int(hum.hand_cx) + 10, int(hum.hand_cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 0),
                    2,
                )
            tag = (
                f"HUMAN WAVING! ({hum.confidence:.2f})"
                if hum.is_waving
                else (f"HUMAN [HAND] ({hum.confidence:.2f})" if hum.hand_extended else f"HUMAN ({hum.confidence:.2f})")
            )
            cv2.putText(
                vis,
                tag,
                (hum.x, max(48, hum.y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

        for f in faces:
            is_target = target_face is not None and f.x == target_face.x and f.y == target_face.y
            color = (0, 230, 0) if f.is_known else (0, 190, 255)
            thickness = 3 if is_target else 1
            cv2.rectangle(vis, (f.x, f.y), (f.x + f.w, f.y + f.h), color, thickness)
            label = (
                f"{f.identity} ({f.similarity:.2f})"
                if f.is_known
                else f"unknown ({f.confidence:.2f})"
            )
            if is_target:
                label = "[TARGET] " + label
            cv2.putText(
                vis,
                label,
                (f.x, max(48, f.y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        # Status banner
        if estop_active:
            status = "E-STOP"
            banner_color = (0, 0, 255)
        elif dog_active:
            mood_tag = dog_mood.upper() if dog_mood else "SITTING"
            status = f"DOG:{mood_tag}"
            banner_color = (80, 220, 255)
        elif search_active and not faces and not (humans or []) and not (objects or []):
            status = "SEARCHING..."
            banner_color = (255, 180, 0)
        elif tracking_active:
            lock_tag = " [LOCK]" if is_locked else ""
            status = (f"TRACK:{target_name}" if target_name else "TRACK") + lock_tag
            banner_color = (0, 220, 0)
        else:
            status = "MANUAL"
            banner_color = (220, 220, 0)

        pose_str = f"J={pose[:4]}" if pose else ""
        gpu_tag = f" [{gpu_label}]" if gpu_label else ""
        cv2.rectangle(vis, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(
            vis,
            f"DOFBOT [{status}]{gpu_tag} FPS:{fps:.1f} F:{len(faces)} H:{len(humans or [])} O:{len(objects or [])} {pose_str}",
            (8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            banner_color,
            2,
        )

        # Draw clickable on-screen arrow pad & action buttons
        for name, (x1, y1, x2, y2, label) in HUD_BUTTONS.items():
            bg = (55, 55, 55)
            border = (180, 180, 180)
            draw_label = label
            if name == "estop":
                bg = (0, 0, 195) if estop_active else (40, 40, 120)
                border = (100, 100, 255)
                draw_label = "RESUME" if estop_active else "E-STOP"
            elif name == "find" and search_active:
                bg = (160, 110, 0)
                border = (255, 220, 80)
            elif name == "track" and tracking_active:
                bg = (0, 130, 0)
                border = (100, 255, 100)
            elif name == "dog" and dog_active:
                bg = (150, 95, 20)
                border = (80, 220, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), bg, -1)
            cv2.rectangle(vis, (x1, y1), (x2, y2), border, 1)
            text_sz = cv2.getTextSize(draw_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)[0]
            tx = x1 + (x2 - x1 - text_sz[0]) // 2
            ty = y1 + (y2 - y1 + text_sz[1]) // 2
            cv2.putText(vis, draw_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        cv2.putText(
            vis,
            "Arrows/WASD/Pad=Move | Click=Look | [f]Find [t]Track [g]DogMode [i]VLM [q]Quit",
            (10, 424),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (225, 225, 225),
            1,
        )
        return vis
