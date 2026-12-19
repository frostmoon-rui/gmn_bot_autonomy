"""Cognitive role division for the GMN autonomy system."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CognitiveRole:
    key: str
    model: str
    role: str
    responsibilities: tuple[str, ...]
    modality: str


COGNITIVE_ROLES: dict[str, CognitiveRole] = {
    "vision": CognitiveRole(
        key="vision",
        model="Hydrogen",
        role="visual_perception",
        responsibilities=("image_questions", "text_recognition", "visual_verification"),
        modality="image_in",
    ),
    "decision_1": CognitiveRole(
        key="decision_1",
        model="Decision 2",
        role="intuition_and_judgment",
        responsibilities=("emotion_recognition", "interest", "motivation", "social_tact"),
        modality="decision",
    ),
    "hydrogen": CognitiveRole(
        key="hydrogen",
        model="Hydrogen",
        role="thinking_and_expression",
        responsibilities=("daily_conversation", "language_organization", "action_planning"),
        modality="text",
    ),
    "neon": CognitiveRole(
        key="neon",
        model="Neon",
        role="deep_thinking",
        responsibilities=("complex_reasoning", "persona_reflection", "long_term_planning"),
        modality="reasoning",
    ),
    "transcribe": CognitiveRole(
        key="transcribe",
        model="Transcribe",
        role="hearing",
        responsibilities=("speech_understanding",),
        modality="audio_in",
    ),
    "nano_banana": CognitiveRole(
        key="nano_banana",
        model="Nano Banana",
        role="drawing",
        responsibilities=("image_generation",),
        modality="image_out",
    ),
    "edge_tts": CognitiveRole(
        key="edge_tts",
        model="Edge TTS",
        role="voice",
        responsibilities=("emotional_speech_expression",),
        modality="audio_out",
    ),
    "sqlite": CognitiveRole(
        key="sqlite",
        model="SQLite",
        role="memory",
        responsibilities=("experiences", "relationships", "preferences", "emotional_states"),
        modality="storage",
    ),
}
