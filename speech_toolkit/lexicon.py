"""Pronunciation lexicon: dictionary + rule-based grapheme-to-phoneme."""
from __future__ import annotations

PHONEMES = ["AA","AE","AH","AO","AW","AY","B","CH","D","DH","EH","ER","EY","F","G",
            "HH","IH","IY","JH","K","L","M","N","NG","OW","OY","P","R","S","SH",
            "T","TH","UH","UW","V","W","Y","Z","ZH"]

BUILTIN = {
    "hello": ["HH","AH","L","OW"], "world": ["W","ER","L","D"],
    "speech": ["S","P","IY","CH"], "recognition": ["R","EH","K","AH","G","N","IH","SH","AH","N"],
    "the": ["DH","AH"], "cat": ["K","AE","T"], "sat": ["S","AE","T"],
    "test": ["T","EH","S","T"], "audio": ["AO","D","IY","OW"],
    "voice": ["V","OY","S"], "signal": ["S","IH","G","N","AH","L"],
    "model": ["M","AA","D","AH","L"], "data": ["D","EY","T","AH"],
    "yes": ["Y","EH","S"], "no": ["N","OW"], "please": ["P","L","IY","Z"],
    "thank": ["TH","AE","NG","K"], "you": ["Y","UW"], "good": ["G","UH","D"],
    "morning": ["M","AO","R","N","IH","NG"], "night": ["N","AY","T"],
}

_DIGRAPHS = {"ch":"CH","sh":"SH","th":"TH","ph":"F","ng":"NG","ck":"K","qu":"K W",
             "ee":"IY","ea":"IY","oo":"UW","ou":"AW","ow":"AW","ay":"EY","ey":"EY",
             "ai":"EY","oa":"OW","ie":"IY","igh":"AY"}
_SINGLES = {"a":"AE","b":"B","c":"K","d":"D","e":"EH","f":"F","g":"G","h":"HH",
            "i":"IH","j":"JH","k":"K","l":"L","m":"M","n":"N","o":"OW","p":"P",
            "r":"R","s":"S","t":"T","u":"AH","v":"V","w":"W","x":"K S","y":"IY","z":"Z"}

def grapheme_to_phoneme(word: str):
    w = "".join(c for c in word.lower() if c.isalpha())
    if w in BUILTIN: return list(BUILTIN[w])
    out, i = [], 0
    while i < len(w):
        if w[i:i+3] in _DIGRAPHS:
            out.extend(_DIGRAPHS[w[i:i+3]].split()); i += 3
        elif w[i:i+2] in _DIGRAPHS:
            out.extend(_DIGRAPHS[w[i:i+2]].split()); i += 2
        elif w[i] == "e" and i == len(w) - 1 and len(w) > 2:
            i += 1  # silent final e
        else:
            out.extend(_SINGLES.get(w[i], "AH").split()); i += 1
    return out

class Lexicon:
    def __init__(self, entries=None):
        self.entries = {k: list(v) for k, v in BUILTIN.items()}
        if entries: self.entries.update({k.lower(): list(v) for k, v in entries.items()})
    def add(self, word, phonemes):
        bad = [p for p in phonemes if p not in PHONEMES]
        if bad: raise ValueError(f"unknown phonemes: {bad}")
        self.entries[word.lower()] = list(phonemes)
    def lookup(self, word: str):
        return list(self.entries.get(word.lower(), grapheme_to_phoneme(word)))
    def contains(self, word: str) -> bool:
        return word.lower() in self.entries
    def pronounce_sentence(self, text: str):
        return {w: self.lookup(w) for w in text.lower().split()}
    def phoneme_sequence(self, text: str):
        seq = []
        for w in text.lower().split(): seq.extend(self.lookup(w)); seq.append("|")
        return seq[:-1] if seq else seq
    def words_for_phonemes(self, phonemes):
        target = list(phonemes)
        return sorted(w for w, p in self.entries.items() if p == target)
    def __len__(self): return len(self.entries)
    def to_dict(self): return dict(self.entries)
