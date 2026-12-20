"""Dataset manifests (JSONL), validation, splits and statistics."""
from __future__ import annotations
import json, random
from dataclasses import dataclass, asdict

@dataclass
class Utterance:
    id: str
    audio_path: str
    transcript: str
    duration_s: float = 0.0
    speaker: str = "unknown"
    language: str = "en"
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls, d): return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

def write_manifest(path: str, utterances) -> int:
    with open(path, "w", encoding="utf-8") as f:
        for u in utterances:
            f.write(json.dumps(u.to_dict() if isinstance(u, Utterance) else u) + "\n")
    return len(utterances)

def read_manifest(path: str):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line: out.append(Utterance.from_dict(json.loads(line)))
    return out

def manifest_to_string(utterances) -> str:
    return "\n".join(json.dumps(u.to_dict()) for u in utterances)

def parse_manifest_string(content: str):
    return [Utterance.from_dict(json.loads(l)) for l in content.splitlines() if l.strip()]

def validate_utterance(u: Utterance):
    errors = []
    if not u.id: errors.append("missing id")
    if not u.audio_path: errors.append(f"{u.id}: missing audio_path")
    if not u.transcript.strip(): errors.append(f"{u.id}: empty transcript")
    if u.duration_s < 0: errors.append(f"{u.id}: negative duration")
    if u.duration_s > 3600: errors.append(f"{u.id}: duration over 1h")
    return errors

def validate_dataset(utterances):
    errors, seen = [], set()
    for u in utterances:
        errors.extend(validate_utterance(u))
        if u.id in seen: errors.append(f"duplicate id: {u.id}")
        seen.add(u.id)
    return errors

def split_dataset(utterances, train: float = 0.8, dev: float = 0.1, seed: int = 42):
    if not (0 < train < 1 and 0 <= dev < 1 and train + dev <= 1):
        raise ValueError("invalid split ratios")
    items = list(utterances); random.Random(seed).shuffle(items)
    n = len(items); n_train = int(n * train); n_dev = int(n * dev)
    return {"train": items[:n_train], "dev": items[n_train:n_train+n_dev],
            "test": items[n_train+n_dev:]}

def dataset_statistics(utterances) -> dict:
    if not utterances:
        return {"count": 0, "total_duration_s": 0.0, "total_words": 0, "speakers": 0, "vocab_size": 0}
    words = [w for u in utterances for w in u.transcript.lower().split()]
    durations = [u.duration_s for u in utterances]
    return {
        "count": len(utterances),
        "total_duration_s": round(sum(durations), 3),
        "mean_duration_s": round(sum(durations)/len(durations), 3),
        "min_duration_s": min(durations), "max_duration_s": max(durations),
        "total_words": len(words), "vocab_size": len(set(words)),
        "speakers": len({u.speaker for u in utterances}),
        "languages": sorted({u.language for u in utterances}),
        "words_per_second": round(len(words)/sum(durations), 3) if sum(durations) else 0.0,
    }

def filter_dataset(utterances, min_duration: float = 0.0, max_duration: float = float("inf"),
                   language: str | None = None):
    return [u for u in utterances if min_duration <= u.duration_s <= max_duration
            and (language is None or u.language == language)]
