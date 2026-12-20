"""Speaker diarization: simple embeddings + k-means clustering."""
from __future__ import annotations
import math, random
from .audio import AudioBuffer
from .features import extract_features, mean_vector
from .vad import Segment, detect_speech_segments

def speaker_embedding(buf: AudioBuffer):
    """Mean MFCC vector (excluding c0 energy) as a crude speaker embedding."""
    rows = extract_features(buf)
    if not rows: return []
    matrix = [r["mfcc"][1:] for r in rows]
    emb = mean_vector(matrix)
    norm = math.sqrt(sum(v*v for v in emb)) or 1.0
    return [v / norm for v in emb]

def cosine_similarity(a, b) -> float:
    if not a or not b: return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) or 1.0
    nb = math.sqrt(sum(y*y for y in b)) or 1.0
    return dot / (na * nb)

def kmeans(vectors, k: int, iterations: int = 50, seed: int = 0):
    if not vectors or k <= 0: return [], []
    k = min(k, len(vectors)); rng = random.Random(seed)
    centroids = [list(v) for v in rng.sample(vectors, k)]
    labels = [0] * len(vectors)
    for _ in range(iterations):
        changed = False
        for i, vec in enumerate(vectors):
            best = min(range(k), key=lambda c: sum((x-y)**2 for x, y in zip(vec, centroids[c])))
            if best != labels[i]: labels[i] = best; changed = True
        for c in range(k):
            members = [v for v, lab in zip(vectors, labels) if lab == c]
            if members: centroids[c] = mean_vector(members)
        if not changed: break
    return labels, centroids

def diarize(buf: AudioBuffer, num_speakers: int = 2, window_s: float = 1.0):
    """Segment by VAD, embed each segment (or fixed windows), cluster."""
    segments = detect_speech_segments(buf)
    if not segments:
        segments = [Segment(0.0, buf.duration_s)]
    # split long segments into windows for clustering granularity
    windows = []
    for seg in segments:
        t = seg.start_s
        while t < seg.end_s:
            windows.append(Segment(t, min(seg.end_s, t + window_s))); t += window_s
    embeddings = [speaker_embedding(buf.slice_seconds(w.start_s, w.end_s)) for w in windows]
    valid = [(w, e) for w, e in zip(windows, embeddings) if e]
    if not valid: return []
    labels, _ = kmeans([e for _, e in valid], num_speakers)
    out = []
    for (window, _), label in zip(valid, labels):
        out.append({"start_s": round(window.start_s, 3), "end_s": round(window.end_s, 3),
                    "speaker": f"SPEAKER_{label:02d}"})
    # merge adjacent same-speaker windows
    merged = []
    for item in out:
        if merged and merged[-1]["speaker"] == item["speaker"] and abs(merged[-1]["end_s"] - item["start_s"]) < 0.05:
            merged[-1]["end_s"] = item["end_s"]
        else: merged.append(dict(item))
    return merged

def speaker_turns(diarization):
    turns = {}
    for seg in diarization:
        turns[seg["speaker"]] = turns.get(seg["speaker"], 0.0) + (seg["end_s"] - seg["start_s"])
    return {k: round(v, 3) for k, v in sorted(turns.items())}

def diarization_error_rate(reference, hypothesis) -> float:
    """Very small DER approximation on a 0.1s grid with best label mapping."""
    if not reference: return 0.0
    end = max(s["end_s"] for s in reference)
    steps = max(1, int(end * 10)); errors = 0
    # try all bijections for <=3 speakers via permutations
    import itertools
    ref_labels = sorted({s["speaker"] for s in reference})
    hyp_labels = sorted({s["speaker"] for s in hypothesis})
    def label_at(segs, t):
        for s in segs:
            if s["start_s"] <= t < s["end_s"]: return s["speaker"]
        return None
    best = steps
    perms = itertools.permutations(hyp_labels) if hyp_labels else [()]
    for perm in perms:
        mapping = dict(zip(ref_labels, perm)); err = 0
        for i in range(steps):
            t = i / 10.0
            if mapping.get(label_at(reference, t)) != label_at(hypothesis, t): err += 1
        best = min(best, err)
    return best / steps
