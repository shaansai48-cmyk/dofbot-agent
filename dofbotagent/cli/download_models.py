#!/usr/bin/env python3
"""
Download OpenCV Model Zoo ONNX weights (YuNet, SFace, MediaPipe Person) and optional
Ultralytics YOLO11n-pose weights into `data/models/`.

Usage:
    dofbot-download-models
    dofbot-download-models --with-yolo
"""
import argparse
import sys
import urllib.request
from pathlib import Path

from dofbotagent.config import MODELS_DIR

ONNX_MODELS: dict[str, str] = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
    "person_detection_mediapipe_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx"
    ),
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download local vision models for dofbot-agent")
    p.add_argument("--dest", default=str(MODELS_DIR), help="Target models directory")
    p.add_argument("--with-yolo", action="store_true", help="Also fetch yolo11n-pose.pt (requires ultralytics)")
    p.add_argument("--force", action="store_true", help="Re-download existing files")
    args = p.parse_args(argv)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    for filename, url in ONNX_MODELS.items():
        target = dest / filename
        if target.exists() and not args.force:
            print(f"[OK] Already exists: {target}")
            continue
        print(f"[DL] {filename} -> {target}")
        urllib.request.urlretrieve(url, target)
        print(f"[OK] Saved ({target.stat().st_size / 1e6:.2f} MB)")

    if args.with_yolo:
        from ultralytics import YOLO

        for yolo_name in ("yolo11n-pose.pt", "yolo11n.pt"):
            yolo_target = dest / yolo_name
            print(f"[DL] Loading/downloading {yolo_target} via Ultralytics...")
            YOLO(str(yolo_target))
            print(f"[OK] Ready: {yolo_target}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
