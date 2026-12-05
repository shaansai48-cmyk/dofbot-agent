"""DofbotAgent — Standalone Multi-Agent Yahboom DOFBOT Controller & GPU Vision Package."""
from dofbotagent.agents.dog_behavior import DogBehaviorEngine, DogMood
from dofbotagent.config import DofbotConfig
from dofbotagent.domain.visual_engine import (
    DynamicVisualController,
    VisualMotionCalculation,
    VisualTargetObservation,
)
from dofbotagent.infrastructure.voice_io import (
    DofbotSpeaker,
    DofbotVoiceAssistant,
    extract_wake_command,
)
from dofbotagent.plugin import DofbotAgentPlugin, create_dofbot_agent

__version__ = "1.2.0"
__all__ = [
    "DofbotConfig",
    "DofbotAgentPlugin",
    "create_dofbot_agent",
    "DynamicVisualController",
    "VisualTargetObservation",
    "VisualMotionCalculation",
    "DogBehaviorEngine",
    "DogMood",
    "DofbotSpeaker",
    "DofbotVoiceAssistant",
    "extract_wake_command",
    "__version__",
]
