"""Validation helpers for audio, text, configs and manifests."""
from __future__ import annotations
import math
from .audio import AudioBuffer

def validate_audio(buf: AudioBuffer, expected_rate: int | None = None):
    errors, warnings = [], []
    if buf.sample_rate <= 0: errors.append("sample_rate must be positive")
    if expected_rate and buf.sample_rate != expected_rate:
        warnings.append(f"sample_rate {buf.sample_rate} != expected {expected_rate}")
    if not buf.samples: errors.append("empty audio")
    if any(math.isnan(s) or math.isinf(s) for s in buf.samples): errors.append("NaN/Inf samples present")
    if buf.peak() > 1.0: errors.append("samples exceed [-1, 1]")
    if buf.samples and buf.peak() < 1e-4: warnings.append("audio is near-silent")
    clipped = sum(1 for s in buf.samples if abs(s) >= 0.999)
    if clipped: warnings.append(f"{clipped} clipped samples")
    return {"valid": not errors, "errors": errors, "warnings": warnings}

def validate_transcript(text: str, max_words: int = 10000):
    errors, warnings = [], []
    if not text or not text.strip(): errors.append("empty transcript")
    if len(text.split()) > max_words: errors.append("transcript too long")
    if text != text.strip(): warnings.append("leading/trailing whitespace")
    if "  " in text: warnings.append("double spaces present")
    return {"valid": not errors, "errors": errors, "warnings": warnings}

def validate_probability_distribution(dist: dict, tol: float = 0.05):
    errors = []
    if not dist: errors.append("empty distribution")
    if any(p < 0 or p > 1 for p in dist.values()): errors.append("probabilities outside [0,1]")
    total = sum(dist.values())
    if dist and abs(total - 1.0) > tol: errors.append(f"probabilities sum to {total:.3f}, not 1")
    return {"valid": not errors, "errors": errors, "warnings": []}

def validate_feature_matrix(matrix, expected_dim: int | None = None):
    errors = []
    if not matrix: errors.append("empty feature matrix")
    dims = {len(row) for row in matrix}
    if len(dims) > 1: errors.append(f"ragged feature matrix dims {dims}")
    if expected_dim and dims and dims != {expected_dim}:
        errors.append(f"expected dim {expected_dim}, got {dims}")
    if any(math.isnan(v) for row in matrix for v in row): errors.append("NaN in features")
    return {"valid": not errors, "errors": errors, "warnings": []}

def require(condition: bool, message: str):
    if not condition: raise ValueError(message)
    return True
