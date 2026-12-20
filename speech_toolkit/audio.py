"""WAV I/O, framing, resampling and signal synthesis (stdlib only)."""
from __future__ import annotations
import io, math, struct, wave
from dataclasses import dataclass

@dataclass
class AudioBuffer:
    samples: list[float]          # mono, normalised to [-1, 1]
    sample_rate: int = 16000
    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0
    @property
    def num_samples(self) -> int:
        return len(self.samples)
    def peak(self) -> float:
        return max((abs(s) for s in self.samples), default=0.0)
    def rms(self) -> float:
        if not self.samples: return 0.0
        return math.sqrt(sum(s*s for s in self.samples) / len(self.samples))
    def slice_seconds(self, start: float, end: float) -> "AudioBuffer":
        a = max(0, int(start * self.sample_rate)); b = min(len(self.samples), int(end * self.sample_rate))
        return AudioBuffer(self.samples[a:b], self.sample_rate)

def _clamp(x: float) -> float:
    return max(-1.0, min(1.0, x))

def write_wav_bytes(buf: AudioBuffer) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(buf.sample_rate)
        frames = b"".join(struct.pack("<h", int(_clamp(s) * 32767)) for s in buf.samples)
        w.writeframes(frames)
    return out.getvalue()

def write_wav(path: str, buf: AudioBuffer) -> None:
    with open(path, "wb") as f: f.write(write_wav_bytes(buf))

def read_wav_bytes(data: bytes) -> AudioBuffer:
    with wave.open(io.BytesIO(data), "rb") as w:
        channels, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        ints = struct.unpack("<%dh" % (len(raw)//2), raw); scale = 32768.0
    elif width == 1:
        ints = tuple(b - 128 for b in raw); scale = 128.0
    elif width == 4:
        ints = struct.unpack("<%di" % (len(raw)//4), raw); scale = 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {width}")
    if channels > 1:  # downmix by averaging channels
        mono = [sum(ints[i:i+channels]) / channels for i in range(0, len(ints) - channels + 1, channels)]
    else:
        mono = list(ints)
    return AudioBuffer([v / scale for v in mono], rate)

def read_wav(path: str) -> AudioBuffer:
    with open(path, "rb") as f: return read_wav_bytes(f.read())

def frame_signal(samples, frame_len: int, hop: int, pad: bool = True):
    """Split into overlapping frames. Returns list of lists."""
    if frame_len <= 0 or hop <= 0: raise ValueError("frame_len and hop must be positive")
    if not samples: return []
    frames = []
    for start in range(0, len(samples), hop):
        frame = list(samples[start:start+frame_len])
        if len(frame) < frame_len:
            if not pad: break
            frame += [0.0] * (frame_len - len(frame))
        frames.append(frame)
        if start + frame_len >= len(samples) and pad: break
    return frames

def resample_linear(buf: AudioBuffer, target_rate: int) -> AudioBuffer:
    if target_rate <= 0: raise ValueError("target_rate must be positive")
    if buf.sample_rate == target_rate or not buf.samples:
        return AudioBuffer(list(buf.samples), target_rate)
    ratio = target_rate / buf.sample_rate
    out_len = int(len(buf.samples) * ratio)
    out = []
    for i in range(out_len):
        pos = i / ratio; lo = int(math.floor(pos)); hi = min(lo + 1, len(buf.samples) - 1)
        frac = pos - lo
        out.append(buf.samples[lo] * (1 - frac) + buf.samples[hi] * frac)
    return AudioBuffer(out, target_rate)

def normalize_peak(buf: AudioBuffer, target: float = 0.95) -> AudioBuffer:
    peak = buf.peak()
    if peak == 0: return AudioBuffer(list(buf.samples), buf.sample_rate)
    gain = target / peak
    return AudioBuffer([_clamp(s * gain) for s in buf.samples], buf.sample_rate)

def synthesize_tone(freq: float = 220.0, seconds: float = 1.0, sample_rate: int = 16000,
                    amplitude: float = 0.5, harmonics: int = 1) -> AudioBuffer:
    n = int(seconds * sample_rate); samples = []
    for i in range(n):
        t = i / sample_rate; v = 0.0
        for h in range(1, harmonics + 1):
            v += math.sin(2 * math.pi * freq * h * t) / h
        # gentle fade in/out to avoid clicks
        env = min(1.0, i / max(1, sample_rate // 100), (n - i) / max(1, sample_rate // 100))
        samples.append(_clamp(amplitude * v * env))
    return AudioBuffer(samples, sample_rate)

def synthesize_speech_like(seconds: float = 1.0, sample_rate: int = 16000, seed: int = 7) -> AudioBuffer:
    """Formant-ish chirping signal with syllable-like amplitude modulation."""
    import random
    rng = random.Random(seed); n = int(seconds * sample_rate); samples = []
    f0 = 120.0
    for i in range(n):
        t = i / sample_rate
        syllable = 0.5 + 0.5 * math.sin(2 * math.pi * 4.0 * t)   # ~4 syllables/sec
        pitch = f0 * (1.0 + 0.15 * math.sin(2 * math.pi * 0.7 * t))
        v = (math.sin(2*math.pi*pitch*t) + 0.6*math.sin(2*math.pi*pitch*2.7*t)
             + 0.3*math.sin(2*math.pi*pitch*5.1*t))
        samples.append(_clamp(0.35 * syllable * v + rng.uniform(-0.005, 0.005)))
    return AudioBuffer(samples, sample_rate)

def concatenate(buffers) -> AudioBuffer:
    if not buffers: return AudioBuffer([], 16000)
    rate = buffers[0].sample_rate
    if any(b.sample_rate != rate for b in buffers): raise ValueError("sample rates differ")
    out = []
    for b in buffers: out.extend(b.samples)
    return AudioBuffer(out, rate)

def silence(seconds: float, sample_rate: int = 16000) -> AudioBuffer:
    return AudioBuffer([0.0] * int(seconds * sample_rate), sample_rate)
