"""Typed configuration for the pipeline."""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict

@dataclass
class FeatureConfig:
    frame_ms: float = 25.0; hop_ms: float = 10.0; num_coeffs: int = 13; num_filters: int = 26

@dataclass
class VadConfig:
    frame_ms: float = 20.0; energy_threshold_db: float = -40.0; hangover: int = 3; merge_gap_s: float = 0.3

@dataclass
class DecoderConfig:
    beam_width: int = 5; lm_weight: float = 0.5; blank: str = "-"

@dataclass
class PipelineConfig:
    sample_rate: int = 16000
    features: FeatureConfig = field(default_factory=FeatureConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    language: str = "en"
    def to_dict(self): return asdict(self)
    def to_json(self): return json.dumps(self.to_dict(), indent=2)
    @classmethod
    def from_dict(cls, data):
        data = dict(data or {})
        return cls(
            sample_rate=data.get("sample_rate", 16000),
            language=data.get("language", "en"),
            features=FeatureConfig(**data.get("features", {})),
            vad=VadConfig(**data.get("vad", {})),
            decoder=DecoderConfig(**data.get("decoder", {})),
        )
    @classmethod
    def from_json(cls, text): return cls.from_dict(json.loads(text))
    def validate(self):
        errors = []
        if self.sample_rate not in (8000, 16000, 22050, 44100, 48000):
            errors.append(f"unusual sample_rate {self.sample_rate}")
        if self.features.frame_ms <= 0 or self.features.hop_ms <= 0:
            errors.append("frame/hop must be positive")
        if self.features.hop_ms > self.features.frame_ms:
            errors.append("hop_ms should not exceed frame_ms")
        if self.decoder.beam_width < 1: errors.append("beam_width must be >= 1")
        if not (0.0 <= self.decoder.lm_weight <= 5.0): errors.append("lm_weight out of range")
        return errors
