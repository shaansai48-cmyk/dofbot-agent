"""
Agent 5 (L1b): Local RTX 3080 Ti Vision-Language Model (VLM) Scene Understanding Agent.
Uses your local Ollama multimodal vision model (default: `qwen3.5:4b`, 3.3 GB VRAM on RTX 3080 Ti)
to answer arbitrary visual questions about the DOFBOT camera's live view (e.g., "who is on the sofa?",
"what objects are on the table?", "describe the room").
"""
import base64
from typing import Optional
import cv2
import numpy as np

from dofbotagent.core.tracing import PipelineTracer
from dofbotagent.config import DofbotConfig


class SceneUnderstandingAgent:
    """L1b Multimodal VLM Scene Agent backed by local Ollama GPU."""

    def __init__(self, config: DofbotConfig):
        self.config = config

    def analyze_image(
        self,
        frame: np.ndarray,
        question: str = "Briefly describe what the robot camera sees: any people (and where they are), objects, and lighting.",
        *,
        tracer: Optional[PipelineTracer] = None,
    ) -> str:
        """Encode BGR frame as JPEG and query the local Ollama VLM (`qwen3.5:4b`)."""
        if frame is None or frame.size == 0:
            return "❌ No camera frame available for VLM scene analysis."

        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return "❌ Failed to encode frame as JPEG."
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        try:
            import ollama  # optional dependency

            resp = ollama.chat(
                model=self.config.vlm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are the vision cortex of a 6-DOF Yahboom DOFBOT desktop robot arm. "
                            "Be concise (2-4 sentences), concrete, and mention relative directions "
                            "(left, center, right, high, low) useful for steering the robot camera."
                        ),
                    },
                    {
                        "role": "user",
                        "content": question,
                        "images": [img_b64],
                    },
                ],
                options={"temperature": 0.1},
                think=False,
            )
            answer = (resp.get("message", {}).get("content") or "").strip()
            if not answer:
                answer = "(VLM returned an empty description.)"
            if tracer is not None:
                tracer.add_stage(
                    stage="L1B_VLM_SCENE_AGENT",
                    status="OK",
                    input_data={"model": self.config.vlm_model, "question": question},
                    transformation="Local RTX 3080 Ti Ollama VLM image analysis",
                    output_data={"answer_preview": answer[:160]},
                )
            return f"👁️ [{self.config.vlm_model}] {answer}"
        except Exception as e:
            if tracer is not None:
                tracer.add_stage(
                    stage="L1B_VLM_SCENE_AGENT",
                    status="ERROR",
                    input_data={"model": self.config.vlm_model, "question": question},
                    transformation="Ollama VLM inference failed",
                    output_data={"error": str(e)},
                )
            return f"❌ Local VLM ({self.config.vlm_model}) error: {e}"
