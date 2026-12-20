"""High-level API-like facade over all subsystems."""
from __future__ import annotations
from .audio import (synthesize_tone, synthesize_speech_like, write_wav_bytes,
                    read_wav_bytes, read_wav)
from .config import PipelineConfig
from .decoder import ctc_collapse, beam_search_decode, greedy_decode, make_frame_probs
from .dtw import TemplateMatcher
from .evaluation import word_error_rate, character_error_rate, corpus_wer
from .features import extract_features
from .lexicon import Lexicon
from .lm import NGramLM
from .persistence import TranscriptRepository
from .pipeline import SpeechPipeline
from .reporting import evaluation_report, report_to_markdown
from .transcript import normalize_text, restore_punctuation, distribute_timestamps, to_srt, to_vtt
from .vad import detect_speech_segments

class SpeechToolkitAPI:
    """One object exposing the whole toolkit (REST-style method surface)."""
    def __init__(self, config: PipelineConfig | None = None, db_path: str = ":memory:"):
        self.pipeline = SpeechPipeline(config)
        self.lexicon = Lexicon()
        self.lm = NGramLM(order=2)
        self.matcher = TemplateMatcher()
        self.repository = TranscriptRepository(db_path)

    # --- synthesis / audio ---
    def synthesize_tone(self, freq=220.0, seconds=1.0, sample_rate=16000) -> bytes:
        return write_wav_bytes(synthesize_tone(freq, seconds, sample_rate))
    def synthesize_speech_like(self, seconds=1.0, sample_rate=16000) -> bytes:
        return write_wav_bytes(synthesize_speech_like(seconds, sample_rate))
    def analyze_wav_bytes(self, data: bytes) -> dict:
        return self.pipeline.analyze_bytes(data)
    def analyze_file(self, path: str) -> dict:
        return self.pipeline.analyze_file(path)
    def vad_segments(self, data: bytes):
        buf = read_wav_bytes(data)
        return [s.to_dict() for s in detect_speech_segments(buf)]
    def features(self, data: bytes, limit: int | None = None):
        rows = extract_features(read_wav_bytes(data))
        return rows[:limit] if limit else rows
    def diarize(self, data: bytes, num_speakers: int = 2) -> dict:
        return self.pipeline.diarize_audio(read_wav_bytes(data), num_speakers)

    # --- text / language ---
    def normalize_text(self, text: str) -> str: return normalize_text(text)
    def format_text(self, text: str) -> str: return restore_punctuation(text)
    def pronounce(self, text: str): return self.lexicon.pronounce_sentence(text)
    def train_lm(self, sentences): self.lm.train(sentences); return {"vocab": len(self.lm.vocab)}
    def lm_score(self, sentence: str) -> float: return self.lm.score_sentence(sentence)
    def lm_perplexity(self, sentences) -> float: return self.lm.perplexity(sentences)
    def predict_next(self, context: str, top_n: int = 5):
        return self.lm.predict_next(context.split(), top_n)

    # --- decoding ---
    def decode_tokens(self, tokens):
        return ctc_collapse(list(tokens))
    def decode_frame_probs(self, frame_probs, beam_width: int = 5):
        tokens, score = beam_search_decode(frame_probs, beam_width)
        greedy, greedy_score = greedy_decode(frame_probs)
        return {"beam_tokens": tokens, "beam_score": score,
                "greedy_tokens": greedy, "greedy_score": greedy_score}
    def demo_decode(self, text: str):
        tokens = list(text.replace(" ", ""))
        return self.decode_frame_probs(make_frame_probs(tokens))

    # --- evaluation / reporting ---
    def word_error_rate(self, reference: str, hypothesis: str) -> dict:
        return word_error_rate(reference, hypothesis).to_dict()
    def character_error_rate(self, reference: str, hypothesis: str) -> dict:
        return character_error_rate(reference, hypothesis).to_dict()
    def evaluate_corpus(self, pairs) -> dict:
        return evaluation_report(list(pairs))
    def evaluate_corpus_markdown(self, pairs) -> str:
        return report_to_markdown(self.evaluate_corpus(pairs))

    # --- subtitles / persistence ---
    def subtitles(self, text: str, duration_s: float) -> dict:
        timed = distribute_timestamps(text, duration_s)
        return {"srt": to_srt(timed), "vtt": to_vtt(timed)}
    def save_transcript(self, text: str, **kwargs) -> str:
        return self.repository.add(text, **kwargs)
    def search_transcripts(self, query: str):
        return self.repository.search(query)
    def health(self) -> dict:
        return {"status": "ok", "lexicon_size": len(self.lexicon),
                "lm_vocab": len(self.lm.vocab), "stored_transcripts": self.repository.count()}
