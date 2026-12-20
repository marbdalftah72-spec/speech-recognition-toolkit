"""End-to-end pipeline orchestration."""
from __future__ import annotations
from .audio import AudioBuffer, read_wav, read_wav_bytes, resample_linear
from .config import PipelineConfig
from .features import extract_features, mean_vector
from .preprocess import remove_dc, pre_emphasis, automatic_gain_control, trim_silence
from .vad import detect_speech_segments, speech_ratio
from .diarization import diarize, speaker_turns
from .transcript import distribute_timestamps, to_srt, to_vtt, restore_punctuation
from .validation import validate_audio

class SpeechPipeline:
    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        errors = self.config.validate()
        if errors: raise ValueError("; ".join(errors))

    def preprocess(self, buf: AudioBuffer) -> AudioBuffer:
        if buf.sample_rate != self.config.sample_rate:
            buf = resample_linear(buf, self.config.sample_rate)
        buf = remove_dc(buf)
        buf = automatic_gain_control(buf, target_rms=0.1)
        return buf

    def analyze(self, buf: AudioBuffer) -> dict:
        validation = validate_audio(buf, self.config.sample_rate)
        processed = self.preprocess(buf)
        segments = detect_speech_segments(
            processed, energy_threshold_db=self.config.vad.energy_threshold_db,
            hangover=self.config.vad.hangover, merge_gap_s=self.config.vad.merge_gap_s)
        features = extract_features(processed, frame_ms=self.config.features.frame_ms,
                                    hop_ms=self.config.features.hop_ms,
                                    num_coeffs=self.config.features.num_coeffs)
        mfccs = [f["mfcc"] for f in features]
        return {
            "duration_s": round(buf.duration_s, 4),
            "sample_rate": buf.sample_rate,
            "num_samples": buf.num_samples,
            "peak": round(buf.peak(), 4), "rms": round(buf.rms(), 4),
            "validation": validation,
            "vad_segments": [s.to_dict() for s in segments],
            "speech_ratio": round(speech_ratio(processed), 4),
            "num_feature_frames": len(features),
            "mean_mfcc": [round(v, 4) for v in mean_vector(mfccs)] if mfccs else [],
            "mean_log_energy": round(sum(f["log_energy"] for f in features)/len(features), 4) if features else 0.0,
            "mean_centroid_hz": round(sum(f["centroid_hz"] for f in features)/len(features), 2) if features else 0.0,
        }

    def analyze_file(self, path: str) -> dict:
        return self.analyze(read_wav(path))

    def analyze_bytes(self, data: bytes) -> dict:
        return self.analyze(read_wav_bytes(data))

    def diarize_audio(self, buf: AudioBuffer, num_speakers: int = 2) -> dict:
        result = diarize(self.preprocess(buf), num_speakers=num_speakers)
        return {"segments": result, "speaker_seconds": speaker_turns(result)}

    def format_transcript(self, text: str, duration_s: float) -> dict:
        formatted = restore_punctuation(text)
        timed = distribute_timestamps(formatted, duration_s)
        return {"text": formatted, "words": [w.to_dict() for w in timed],
                "srt": to_srt(timed), "vtt": to_vtt(timed)}

    def run(self, buf: AudioBuffer, transcript_hint: str = "", num_speakers: int = 1) -> dict:
        """Full run: analysis + optional diarization + transcript formatting."""
        result = {"analysis": self.analyze(buf)}
        if num_speakers > 1:
            result["diarization"] = self.diarize_audio(buf, num_speakers)
        if transcript_hint:
            result["transcript"] = self.format_transcript(transcript_hint, buf.duration_s)
        return result
