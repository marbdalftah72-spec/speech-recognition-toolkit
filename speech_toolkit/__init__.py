"""Speech Recognition Toolkit — stdlib-only speech pipeline platform."""
from .api import SpeechToolkitAPI
from .audio import AudioBuffer, read_wav, write_wav, synthesize_tone, synthesize_speech_like
from .config import PipelineConfig
from .evaluation import word_error_rate, character_error_rate, corpus_wer
from .pipeline import SpeechPipeline
from .transcript import normalize_text

__version__ = "1.0.0"
__all__ = ["SpeechToolkitAPI", "SpeechPipeline", "PipelineConfig", "AudioBuffer",
           "read_wav", "write_wav", "synthesize_tone", "synthesize_speech_like",
           "word_error_rate", "character_error_rate", "corpus_wer", "normalize_text",
           "__version__"]
