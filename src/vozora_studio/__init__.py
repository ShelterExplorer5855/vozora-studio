"""Vozora Studio — paquete principal v1.1.0."""

from .audio_pipeline import (
    AudioAssemblyResult,
    AudioPipeline,
    NormalizationConfig,
    PauseConfig,
)
from .benchmarks import BenchmarkRecord, BenchmarkStore
from .engine import (
    OmniVoiceEngine,
    SegmentSynthesisResult,
    VoiceReferenceSpec,
)
from .importers import ImportedDocument, import_document, parse_markdown, parse_srt, parse_txt
from .pipeline import (
    LongFormSynthesisPipeline,
    ProgressEvent,
    SynthesisRequest,
    SynthesisResult,
)
from .presets import (
    DEFAULT_PRESET_NAME,
    OPTIMIZED_PRESETS,
    PRESETS,
    REQUIRED_VOICE_KEYS,
    VoicePreset,
    get_preset,
    get_preset_parameters,
    list_preset_names,
    load_voice_profiles,
)
from .segmentation import SegmentationConfig, TextSegment, segment_text
from .storage import JobManifest, JobSegmentState, JobStorage

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "AudioAssemblyResult",
    "AudioPipeline",
    "BenchmarkRecord",
    "BenchmarkStore",
    "DEFAULT_PRESET_NAME",
    "ImportedDocument",
    "JobManifest",
    "JobSegmentState",
    "JobStorage",
    "LongFormSynthesisPipeline",
    "NormalizationConfig",
    "OPTIMIZED_PRESETS",
    "OmniVoiceEngine",
    "PRESETS",
    "PauseConfig",
    "ProgressEvent",
    "REQUIRED_VOICE_KEYS",
    "SegmentSynthesisResult",
    "SegmentationConfig",
    "SynthesisRequest",
    "SynthesisResult",
    "TextSegment",
    "VoicePreset",
    "VoiceReferenceSpec",
    "get_preset",
    "get_preset_parameters",
    "import_document",
    "list_preset_names",
    "load_voice_profiles",
    "parse_markdown",
    "parse_srt",
    "parse_txt",
    "segment_text",
]
