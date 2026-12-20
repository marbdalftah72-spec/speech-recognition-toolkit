"""Voice-activity detection and endpointing."""
from __future__ import annotations
import math
from dataclasses import dataclass
from .audio import AudioBuffer, frame_signal
from .features import zero_crossing_rate

@dataclass
class Segment:
    start_s: float
    end_s: float
    label: str = "speech"
    @property
    def duration_s(self) -> float: return max(0.0, self.end_s - self.start_s)
    def to_dict(self): return {"start_s": round(self.start_s,4), "end_s": round(self.end_s,4),
                               "duration_s": round(self.duration_s,4), "label": self.label}

def frame_decisions(buf: AudioBuffer, frame_ms: float = 20.0, energy_threshold_db: float = -40.0,
                    zcr_max: float = 0.6):
    frame_len = max(16, int(buf.sample_rate * frame_ms / 1000))
    frames = frame_signal(buf.samples, frame_len, frame_len)
    energies = [sum(x*x for x in f)/len(f) for f in frames]
    peak = max(energies) if energies else 0.0
    decisions = []
    for frame, energy in zip(frames, energies):
        if peak == 0: decisions.append(False); continue
        db = 10 * math.log10(max(energy, 1e-12) / peak)
        decisions.append(db >= energy_threshold_db and zero_crossing_rate(frame) <= zcr_max)
    return decisions, frame_len

def smooth_decisions(decisions, hangover: int = 3, min_speech: int = 2):
    """Hangover: keep speech alive briefly after it ends; drop tiny blips."""
    out = list(decisions); countdown = 0
    for i, d in enumerate(decisions):
        if d: countdown = hangover
        elif countdown > 0: out[i] = True; countdown -= 1
    # remove runs shorter than min_speech (original runs)
    i = 0
    while i < len(out):
        if out[i]:
            j = i
            while j < len(out) and out[j]: j += 1
            if j - i < min_speech:
                for k in range(i, j): out[k] = False
            i = j
        else: i += 1
    return out

def decisions_to_segments(decisions, frame_len: int, sample_rate: int, merge_gap_s: float = 0.3):
    segments = []; i = 0; frame_s = frame_len / sample_rate
    while i < len(decisions):
        if decisions[i]:
            j = i
            while j < len(decisions) and decisions[j]: j += 1
            segments.append(Segment(i*frame_s, j*frame_s)); i = j
        else: i += 1
    if not segments: return segments
    merged = [segments[0]]
    for seg in segments[1:]:
        if seg.start_s - merged[-1].end_s <= merge_gap_s:
            merged[-1] = Segment(merged[-1].start_s, seg.end_s)
        else: merged.append(seg)
    return merged

def detect_speech_segments(buf: AudioBuffer, **kwargs):
    decisions, frame_len = frame_decisions(
        buf, frame_ms=kwargs.get("frame_ms", 20.0),
        energy_threshold_db=kwargs.get("energy_threshold_db", -40.0))
    decisions = smooth_decisions(decisions, hangover=kwargs.get("hangover", 3))
    return decisions_to_segments(decisions, frame_len, buf.sample_rate,
                                 merge_gap_s=kwargs.get("merge_gap_s", 0.3))

def speech_ratio(buf: AudioBuffer, **kwargs) -> float:
    if buf.duration_s == 0: return 0.0
    segs = detect_speech_segments(buf, **kwargs)
    return min(1.0, sum(s.duration_s for s in segs) / buf.duration_s)

def endpoint(buf: AudioBuffer, **kwargs):
    """Return (start_s, end_s) of first..last speech, or None."""
    segs = detect_speech_segments(buf, **kwargs)
    if not segs: return None
    return (segs[0].start_s, segs[-1].end_s)
