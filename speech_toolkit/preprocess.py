"""Signal preprocessing: DC removal, pre-emphasis, denoising, AGC."""
from __future__ import annotations
import math
from .audio import AudioBuffer, frame_signal
from .features import dft_magnitudes

def remove_dc(buf: AudioBuffer) -> AudioBuffer:
    if not buf.samples: return AudioBuffer([], buf.sample_rate)
    mean = sum(buf.samples) / len(buf.samples)
    return AudioBuffer([s - mean for s in buf.samples], buf.sample_rate)

def pre_emphasis(buf: AudioBuffer, coeff: float = 0.97) -> AudioBuffer:
    if not buf.samples: return AudioBuffer([], buf.sample_rate)
    out = [buf.samples[0]]
    for prev, cur in zip(buf.samples, buf.samples[1:]):
        out.append(cur - coeff * prev)
    return AudioBuffer(out, buf.sample_rate)

def de_emphasis(buf: AudioBuffer, coeff: float = 0.97) -> AudioBuffer:
    out = []
    for s in buf.samples:
        out.append(s + (coeff * out[-1] if out else 0.0))
    return AudioBuffer(out, buf.sample_rate)

def moving_average(buf: AudioBuffer, window: int = 5) -> AudioBuffer:
    if window <= 1 or not buf.samples: return AudioBuffer(list(buf.samples), buf.sample_rate)
    half = window // 2; out = []
    for i in range(len(buf.samples)):
        lo, hi = max(0, i-half), min(len(buf.samples), i+half+1)
        out.append(sum(buf.samples[lo:hi]) / (hi-lo))
    return AudioBuffer(out, buf.sample_rate)

def automatic_gain_control(buf: AudioBuffer, target_rms: float = 0.1, max_gain: float = 20.0) -> AudioBuffer:
    rms = buf.rms()
    if rms == 0: return AudioBuffer(list(buf.samples), buf.sample_rate)
    gain = min(max_gain, target_rms / rms)
    return AudioBuffer([max(-1.0, min(1.0, s*gain)) for s in buf.samples], buf.sample_rate)

def estimate_noise_floor(buf: AudioBuffer, frame_len: int = 400, percentile: float = 10.0) -> float:
    frames = frame_signal(buf.samples, frame_len, frame_len)
    if not frames: return 0.0
    energies = sorted(sum(x*x for x in f)/len(f) for f in frames)
    idx = min(len(energies)-1, int(len(energies) * percentile / 100.0))
    return math.sqrt(energies[idx])

def spectral_gate(buf: AudioBuffer, threshold_db: float = -35.0, frame_len: int = 400, hop: int = 200) -> AudioBuffer:
    """Simple frame-energy gate: attenuate frames below threshold rel. to peak frame."""
    frames = frame_signal(buf.samples, frame_len, hop)
    if not frames: return AudioBuffer([], buf.sample_rate)
    energies = [sum(x*x for x in f)/len(f) for f in frames]
    peak = max(energies) or 1e-12
    out = [0.0] * len(buf.samples); weights = [0.0] * len(buf.samples)
    for idx, frame in enumerate(frames):
        db = 10 * math.log10(max(energies[idx], 1e-12) / peak)
        gain = 1.0 if db >= threshold_db else 0.05
        start = idx * hop
        for j, x in enumerate(frame):
            pos = start + j
            if pos < len(out):
                out[pos] += x * gain; weights[pos] += 1.0
    return AudioBuffer([o / w if w else 0.0 for o, w in zip(out, weights)], buf.sample_rate)

def signal_to_noise_ratio_db(signal: AudioBuffer, noise: AudioBuffer) -> float:
    sp = sum(s*s for s in signal.samples); np_ = sum(s*s for s in noise.samples)
    if np_ == 0: return float("inf")
    if sp == 0: return float("-inf")
    return 10 * math.log10(sp / np_)

def clip_samples(buf: AudioBuffer, limit: float = 0.99) -> AudioBuffer:
    return AudioBuffer([max(-limit, min(limit, s)) for s in buf.samples], buf.sample_rate)

def trim_silence(buf: AudioBuffer, threshold: float = 0.01, pad_ms: float = 50.0) -> AudioBuffer:
    idx = [i for i, s in enumerate(buf.samples) if abs(s) >= threshold]
    if not idx: return AudioBuffer([], buf.sample_rate)
    pad = int(buf.sample_rate * pad_ms / 1000)
    lo = max(0, idx[0]-pad); hi = min(len(buf.samples), idx[-1]+pad+1)
    return AudioBuffer(buf.samples[lo:hi], buf.sample_rate)
