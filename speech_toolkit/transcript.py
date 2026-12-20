"""Transcript normalisation, formatting, SRT/VTT export."""
from __future__ import annotations
import re
from dataclasses import dataclass

_ONES = {"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,
         "ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,"sixteen":16,
         "seventeen":17,"eighteen":18,"nineteen":19}
_TENS = {"twenty":20,"thirty":30,"forty":40,"fifty":50,"sixty":60,"seventy":70,"eighty":80,"ninety":90}
_CONTRACTIONS = {"don't":"do not","can't":"cannot","won't":"will not","it's":"it is",
                 "i'm":"i am","we're":"we are","they're":"they are","isn't":"is not","didn't":"did not"}

def expand_contractions(text: str) -> str:
    return " ".join(_CONTRACTIONS.get(w.lower(), w) for w in text.split())

def words_to_numbers(text: str) -> str:
    tokens, out, i = text.lower().split(), [], 0
    while i < len(tokens):
        tok = tokens[i].strip(".,!?")
        if tok in _TENS and i+1 < len(tokens) and tokens[i+1].strip(".,!?") in _ONES and _ONES[tokens[i+1].strip(".,!?")] < 10:
            out.append(str(_TENS[tok] + _ONES[tokens[i+1].strip(".,!?")])); i += 2
        elif tok in _ONES: out.append(str(_ONES[tok])); i += 1
        elif tok in _TENS: out.append(str(_TENS[tok])); i += 1
        elif tok == "hundred" and out and out[-1].isdigit():
            out[-1] = str(int(out[-1]) * 100); i += 1
        else: out.append(tokens[i]); i += 1
    return " ".join(out)

def normalize_text(text: str, numbers: bool = True) -> str:
    text = expand_contractions(text.lower())
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if numbers: text = words_to_numbers(text)
    return text

def restore_punctuation(text: str) -> str:
    """Heuristic: capitalise sentence starts, ensure terminal period."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text: return text
    parts = re.split(r"(?<=[.!?])\s+", text)
    fixed = []
    for part in parts:
        if part: fixed.append(part[0].upper() + part[1:])
    out = " ".join(fixed)
    if out and out[-1] not in ".!?": out += "."
    out = re.sub(r"\bi\b", "I", out)
    return out

@dataclass
class TimedWord:
    word: str; start_s: float; end_s: float; confidence: float = 1.0
    def to_dict(self): return {"word": self.word, "start_s": round(self.start_s,3),
                               "end_s": round(self.end_s,3), "confidence": round(self.confidence,4)}

def distribute_timestamps(text: str, duration_s: float, start_s: float = 0.0):
    words = text.split()
    if not words or duration_s <= 0: return []
    weights = [max(1, len(w)) for w in words]; total = sum(weights)
    out, cursor = [], start_s
    for word, weight in zip(words, weights):
        span = duration_s * weight / total
        out.append(TimedWord(word, cursor, cursor + span)); cursor += span
    return out

def _srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000)); h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def _vtt_time(seconds: float) -> str:
    return _srt_time(seconds).replace(",", ".")

def chunk_words(timed, max_words: int = 8):
    return [timed[i:i+max_words] for i in range(0, len(timed), max_words)]

def to_srt(timed, max_words: int = 8) -> str:
    blocks = []
    for idx, chunk in enumerate(chunk_words(timed, max_words), 1):
        text = " ".join(w.word for w in chunk)
        blocks.append(f"{idx}\n{_srt_time(chunk[0].start_s)} --> {_srt_time(chunk[-1].end_s)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")

def to_vtt(timed, max_words: int = 8) -> str:
    blocks = ["WEBVTT"]
    for chunk in chunk_words(timed, max_words):
        text = " ".join(w.word for w in chunk)
        blocks.append(f"{_vtt_time(chunk[0].start_s)} --> {_vtt_time(chunk[-1].end_s)}\n{text}")
    return "\n\n".join(blocks) + "\n"

def parse_srt(content: str):
    entries = []
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = [l for l in block.splitlines() if l.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            start, end = [p.strip() for p in lines[1].split("-->")]
            def parse(t):
                h, m, rest = t.split(":"); s, ms = rest.split(",")
                return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000
            entries.append({"start_s": parse(start), "end_s": parse(end), "text": " ".join(lines[2:])})
    return entries

def word_count(text: str) -> int: return len(text.split())
def speaking_rate_wpm(text: str, duration_s: float) -> float:
    return word_count(text) / (duration_s / 60.0) if duration_s > 0 else 0.0
