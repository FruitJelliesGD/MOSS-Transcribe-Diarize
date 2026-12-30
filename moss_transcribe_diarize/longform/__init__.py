"""Long-media transcription with a fixed per-window memory envelope."""

from .audio import (
    AudioSpool,
    AudioSpoolError,
    copy_audio_range,
    decode_audio_to_wav,
    has_audio_signal,
    read_audio_range,
)
from .merge import (
    MergeResult,
    MergeStats,
    assemble_window_transcripts,
    assemble_window_transcripts_detailed,
)
from .service import LongformError, LongformOptions, LongformTranscriber
from .speaker_reid import (
    MfccVoiceEmbedder,
    SpeakerReidConfig,
    SpeakerReidentifier,
    SpeakerReidStats,
    VoiceEmbedder,
    VoiceFeatures,
)

__all__ = [
    "AudioSpool",
    "AudioSpoolError",
    "LongformError",
    "LongformOptions",
    "LongformTranscriber",
    "MfccVoiceEmbedder",
    "MergeResult",
    "MergeStats",
    "SpeakerReidentifier",
    "SpeakerReidConfig",
    "SpeakerReidStats",
    "VoiceEmbedder",
    "VoiceFeatures",
    "assemble_window_transcripts",
    "assemble_window_transcripts_detailed",
    "copy_audio_range",
    "decode_audio_to_wav",
    "has_audio_signal",
    "read_audio_range",
]
