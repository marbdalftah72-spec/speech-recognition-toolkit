"""Spectral feature extraction: DFT, mel filterbank, MFCC-style features."""
from __future__ import annotations
import math
from functools import lru_cache
from .audio import AudioBuffer, frame_signal

def hamming_window(n: int):
    if n <= 1: return [1.0] * n
    return [0.54 - 0.46 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]

def hann_window(n: int):
    if n <= 1: return [1.0] * n
    return [0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1)) for i in range(n)]

def _fft(values):
    """Iterative Cooley-Tukey FFT; len(values) must be a power of two."""
    n = len(values); a = list(values); j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit: j ^= bit; bit >>= 1
        j |= bit
        if i < j: a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = -2 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1.0 + 0j
            for k in range(length // 2):
                u = a[i + k]; v = a[i + k + length // 2] * w
                a[i + k] = u + v; a[i + k + length // 2] = u - v
                w *= wlen
        length <<= 1
    return a

def next_pow2(n: int) -> int:
    p = 1
    while p < n: p <<= 1
    return p

def dft_magnitudes(frame):
    """Magnitude spectrum via FFT, zero-padded to next power of two."""
    size = next_pow2(max(2, len(frame)))
    spectrum = _fft([complex(x, 0.0) for x in frame] + [0j] * (size - len(frame)))
    return [abs(v) for v in spectrum[:size // 2 + 1]]

def power_spectrum(frame):
    return [m * m for m in dft_magnitudes(frame)]

def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)

def mel_to_hz(mel: float) -> float:
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)

@lru_cache(maxsize=32)
def _mel_filterbank_cached(num_filters, fft_size, sample_rate, low_hz, high_hz):
    return _build_mel_filterbank(num_filters, fft_size, sample_rate, low_hz, high_hz)

def mel_filterbank(num_filters: int = 26, fft_size: int = 512, sample_rate: int = 16000,
                   low_hz: float = 0.0, high_hz: float | None = None):
    return _mel_filterbank_cached(num_filters, fft_size, sample_rate, low_hz,
                                   high_hz or sample_rate / 2)

def _build_mel_filterbank(num_filters, fft_size, sample_rate, low_hz, high_hz):
    high_hz = high_hz or sample_rate / 2
    low_mel, high_mel = hz_to_mel(low_hz), hz_to_mel(high_hz)
    points = [mel_to_hz(low_mel + (high_mel - low_mel) * i / (num_filters + 1))
              for i in range(num_filters + 2)]
    bins = [int(math.floor((fft_size + 1) * p / sample_rate)) for p in points]
    filters = []
    for m in range(num_filters):
        filt = [0.0] * (fft_size // 2 + 1)
        left, centre, right = bins[m], bins[m+1], bins[m+2]
        for k in range(left, centre):
            if centre > left: filt[k] = (k - left) / (centre - left)
        for k in range(centre, right):
            if right > centre: filt[k] = (right - k) / (right - centre)
        filters.append(filt)
    return filters

def log_mel_energies(frame, filters):
    power = power_spectrum(frame)
    out = []
    for filt in filters:
        energy = sum(p * f for p, f in zip(power, filt))
        out.append(math.log(max(energy, 1e-12)))
    return out

def dct(values, num_coeffs: int = 13):
    n = len(values); out = []
    for k in range(num_coeffs):
        total = sum(v * math.cos(math.pi * k * (i + 0.5) / n) for i, v in enumerate(values))
        out.append(total * math.sqrt(2.0 / n) if k else total / math.sqrt(n))
    return out

def mfcc_frame(frame, sample_rate: int = 16000, num_coeffs: int = 13, num_filters: int = 26):
    window = hamming_window(len(frame))
    windowed = [x * w for x, w in zip(frame, window)]
    filters = mel_filterbank(num_filters, next_pow2(max(2, len(frame))), sample_rate)
    return dct(log_mel_energies(windowed, filters), num_coeffs)

def zero_crossing_rate(frame) -> float:
    if len(frame) < 2: return 0.0
    crossings = sum(1 for a, b in zip(frame, frame[1:]) if (a >= 0) != (b >= 0))
    return crossings / (len(frame) - 1)

def frame_energy(frame) -> float:
    return sum(x * x for x in frame)

def log_energy(frame) -> float:
    return math.log(max(frame_energy(frame), 1e-12))

def spectral_centroid(frame, sample_rate: int = 16000) -> float:
    mags = dft_magnitudes(frame); total = sum(mags)
    if total == 0: return 0.0
    return sum((i * sample_rate / (2 * max(1, len(mags)-1))) * m for i, m in enumerate(mags)) / total

def extract_features(buf: AudioBuffer, frame_ms: float = 25.0, hop_ms: float = 10.0,
                     num_coeffs: int = 13):
    """Return list of dicts: mfcc + energy + zcr + centroid per frame."""
    frame_len = max(16, int(buf.sample_rate * frame_ms / 1000))
    hop = max(1, int(buf.sample_rate * hop_ms / 1000))
    rows = []
    for idx, frame in enumerate(frame_signal(buf.samples, frame_len, hop)):
        rows.append({
            "index": idx,
            "time_s": round(idx * hop / buf.sample_rate, 6),
            "mfcc": mfcc_frame(frame, buf.sample_rate, num_coeffs),
            "log_energy": log_energy(frame),
            "zcr": zero_crossing_rate(frame),
            "centroid_hz": spectral_centroid(frame, buf.sample_rate),
        })
    return rows

def delta_features(matrix):
    """First-order deltas of a feature matrix (list of vectors)."""
    if not matrix: return []
    out = []
    for i, row in enumerate(matrix):
        prev = matrix[max(0, i-1)]; nxt = matrix[min(len(matrix)-1, i+1)]
        out.append([(n - p) / 2.0 for n, p in zip(nxt, prev)])
    return out

def mean_vector(matrix):
    if not matrix: return []
    dim = len(matrix[0])
    return [sum(r[d] for r in matrix) / len(matrix) for d in range(dim)]

def cmvn(matrix):
    """Cepstral mean & variance normalisation."""
    if not matrix: return []
    mean = mean_vector(matrix); dim = len(mean)
    var = [sum((r[d]-mean[d])**2 for r in matrix) / len(matrix) for d in range(dim)]
    std = [math.sqrt(v) or 1.0 for v in var]
    return [[(r[d]-mean[d]) / std[d] for d in range(dim)] for r in matrix]
