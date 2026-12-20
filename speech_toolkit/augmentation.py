"""Data augmentation for robustness training / testing."""
from __future__ import annotations
import math, random
from .audio import AudioBuffer, resample_linear

def apply_gain(buf: AudioBuffer, gain_db: float) -> AudioBuffer:
    factor = 10 ** (gain_db / 20.0)
    return AudioBuffer([max(-1.0, min(1.0, s*factor)) for s in buf.samples], buf.sample_rate)

def add_white_noise(buf: AudioBuffer, snr_db: float = 20.0, seed: int = 0) -> AudioBuffer:
    rng = random.Random(seed)
    power = sum(s*s for s in buf.samples) / max(1, len(buf.samples))
    noise_power = power / (10 ** (snr_db / 10.0)) if power else 0.001
    sigma = math.sqrt(noise_power)
    return AudioBuffer([max(-1.0, min(1.0, s + rng.gauss(0, sigma))) for s in buf.samples],
                       buf.sample_rate)

def speed_perturb(buf: AudioBuffer, factor: float) -> AudioBuffer:
    """Speed up (>1) / slow down (<1) by resampling then restoring rate label."""
    if factor <= 0: raise ValueError("factor must be positive")
    resampled = resample_linear(buf, int(buf.sample_rate / factor))
    return AudioBuffer(resampled.samples, buf.sample_rate)

def time_shift(buf: AudioBuffer, shift_ms: float) -> AudioBuffer:
    shift = int(buf.sample_rate * shift_ms / 1000)
    if shift >= 0:
        samples = [0.0]*shift + buf.samples[:len(buf.samples)-shift] if shift else list(buf.samples)
    else:
        samples = buf.samples[-shift:] + [0.0]*(-shift)
    return AudioBuffer(samples[:len(buf.samples)], buf.sample_rate)

def random_crop(buf: AudioBuffer, crop_s: float, seed: int = 0) -> AudioBuffer:
    crop = int(crop_s * buf.sample_rate)
    if crop >= len(buf.samples): return AudioBuffer(list(buf.samples), buf.sample_rate)
    start = random.Random(seed).randint(0, len(buf.samples) - crop)
    return AudioBuffer(buf.samples[start:start+crop], buf.sample_rate)

def spec_augment(matrix, freq_masks: int = 1, time_masks: int = 1,
                 max_freq_width: int = 4, max_time_width: int = 5, seed: int = 0):
    """SpecAugment-style masking on a feature matrix (copy returned)."""
    if not matrix: return []
    rng = random.Random(seed)
    out = [list(row) for row in matrix]; dim = len(out[0])
    for _ in range(freq_masks):
        width = rng.randint(1, max(1, min(max_freq_width, dim)))
        start = rng.randint(0, dim - width)
        for row in out:
            for d in range(start, start+width): row[d] = 0.0
    for _ in range(time_masks):
        width = rng.randint(1, max(1, min(max_time_width, len(out))))
        start = rng.randint(0, len(out) - width)
        for i in range(start, start+width): out[i] = [0.0]*dim
    return out

def mix_buffers(a: AudioBuffer, b: AudioBuffer, ratio: float = 0.5) -> AudioBuffer:
    if a.sample_rate != b.sample_rate: raise ValueError("sample rates differ")
    n = max(len(a.samples), len(b.samples)); out = []
    for i in range(n):
        av = a.samples[i] if i < len(a.samples) else 0.0
        bv = b.samples[i] if i < len(b.samples) else 0.0
        out.append(max(-1.0, min(1.0, ratio*av + (1-ratio)*bv)))
    return AudioBuffer(out, a.sample_rate)

def augment_pipeline(buf: AudioBuffer, seed: int = 0) -> AudioBuffer:
    rng = random.Random(seed)
    out = apply_gain(buf, rng.uniform(-6, 6))
    out = add_white_noise(out, snr_db=rng.uniform(15, 30), seed=seed)
    out = speed_perturb(out, rng.choice([0.9, 1.0, 1.1]))
    return out
