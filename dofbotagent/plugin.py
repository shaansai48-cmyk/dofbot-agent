"""
Universal Plugin Adapter for DofbotAgent.
Works standalone in any Python agent harness AND natively implements
`gemina.core.interfaces.SubAgentPlugin` when `gemina` is installed.
"""
from dataclasses import dataclass, field
from typing import Any

from dofbotagent.agents.orchestrator import DofbotMultiAgentOrchestrator
from dofbotagent.application.command_router import DofbotCommandRouter
from dofbotagent.config import DofbotConfig
from dofbotagent.core.tracing import PipelineTracer

try:
    from gemina.core.interfaces import AgentCapability
    from gemina.core.interfaces import SubAgentPlugin as _BasePlugin
except ImportError:
    @dataclass(frozen=True)
    class AgentCapability:  # type: ignore[no-redef]
        name: str
        description: str
        triggers: list[str] = field(default_factory=list)

    class _BasePlugin:  # type: ignore[no-redef]
        pass


class DofbotAgentPlugin(_BasePlugin):
    """Pluggable adapter exposing the 5-Agent DOFBOT Robotics Stack to any Python harness."""

    def __init__(self, config: DofbotConfig | None = None):
        self.orchestrator = DofbotMultiAgentOrchestrator(config=config)
        self.router = DofbotCommandRouter(self.orchestrator)

    @property
    def agent_id(self) -> str:
        return "dofbotagent"

    @property
    def description(self) -> str:
        return (
            "Multi-Agent Yahboom DOFBOT 6-DOF Robot Arm Controller, GPU YOLO11-pose + YuNet/SFace "
            "Facial Recognition Tracker & Local VLM Scene Agent."
        )

    def capabilities(self) -> list[AgentCapability]:
        return [
            AgentCapability(
                "robot_control",
                "Move individual servos, 6-DOF poses, waves, nods, gripper, RGB LED, and E-STOP",
                ["/status", "/pose", "/home", "/look", "/look_up", "/servo", "/move", "/wave", "/nod", "/grip", "/rgb", "/estop", "/torque"],
            ),
            AgentCapability(
                "scenarios_and_calibration",
                "Run Yahboom pre-created action groups, onboard scenarios, and midpoint calibration",
                ["/action", "/scenario", "/calibrate"],
            ),
            AgentCapability(
                "gpu_vision_and_vlm",
                "Stream MJPEG video from DOFBOT, run CUDA YOLO11-pose + YuNet/SFace recognition, autonomous human search, and Ollama VLM scene Q&A",
                ["/see", "/describe", "/vlm", "/enroll", "/faces", "/forget", "/find", "/track"],
            ),
        ]

    def health_status(self) -> dict[str, Any]:
        return self.orchestrator.health_status()

    def handle_message(self, text: str, tracer: PipelineTracer | None = None) -> str:
        own_tracer = False
        if tracer is None:
            tracer = PipelineTracer(
                flow="plugin_call",
                source="harness",
                prefix="dofbot-plugin",
                trace_file_path=self.orchestrator.config.pipeline_trace_path,
            )
            own_tracer = True
        reply = self.router.execute_text(text, tracer=tracer)
        if own_tracer:
            tracer.complete("COMPLETED")
        return reply

    def poll_external_events(self) -> int:
        if not (self.orchestrator.tracking_active or self.orchestrator.search_active):
            return 0
        _, res = self.orchestrator.tracking_tick()
        return 1 if (res is not None and res.success) else 0


def create_dofbot_agent(config: DofbotConfig | None = None) -> DofbotAgentPlugin:
    """Factory function to instantiate DofbotAgentPlugin."""
    return DofbotAgentPlugin(config=config)
