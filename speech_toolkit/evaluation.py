"""WER/CER evaluation with Levenshtein alignment."""
from __future__ import annotations
from dataclasses import dataclass, field

def levenshtein(ref, hyp):
    """Return (distance, alignment ops) where ops are (op, ref_tok, hyp_tok)."""
    n, m = len(ref), len(hyp)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            sub = dp[i-1][j-1] + (0 if ref[i-1] == hyp[j-1] else 1)
            dp[i][j] = min(sub, dp[i-1][j]+1, dp[i][j-1]+1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (0 if ref[i-1]==hyp[j-1] else 1):
            ops.append(("ok" if ref[i-1]==hyp[j-1] else "sub", ref[i-1], hyp[j-1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            ops.append(("del", ref[i-1], None)); i -= 1
        else:
            ops.append(("ins", None, hyp[j-1])); j -= 1
    ops.reverse()
    return dp[n][m], ops

@dataclass
class ErrorRate:
    substitutions: int = 0; deletions: int = 0; insertions: int = 0
    reference_length: int = 0; alignment: list = field(default_factory=list)
    @property
    def errors(self): return self.substitutions + self.deletions + self.insertions
    @property
    def rate(self): return self.errors / self.reference_length if self.reference_length else (0.0 if self.errors == 0 else float("inf"))
    def to_dict(self):
        return {"substitutions": self.substitutions, "deletions": self.deletions,
                "insertions": self.insertions, "reference_length": self.reference_length,
                "errors": self.errors, "rate": round(self.rate, 6)}

def _rate(ref_tokens, hyp_tokens) -> ErrorRate:
    _, ops = levenshtein(ref_tokens, hyp_tokens)
    result = ErrorRate(reference_length=len(ref_tokens), alignment=ops)
    for op, _, _ in ops:
        if op == "sub": result.substitutions += 1
        elif op == "del": result.deletions += 1
        elif op == "ins": result.insertions += 1
    return result

def word_error_rate(reference: str, hypothesis: str) -> ErrorRate:
    return _rate(reference.lower().split(), hypothesis.lower().split())

def character_error_rate(reference: str, hypothesis: str) -> ErrorRate:
    return _rate(list(reference.lower().replace(" ", "")), list(hypothesis.lower().replace(" ", "")))

def corpus_wer(pairs) -> ErrorRate:
    """Micro-averaged WER over (reference, hypothesis) pairs."""
    total = ErrorRate()
    for ref, hyp in pairs:
        r = word_error_rate(ref, hyp)
        total.substitutions += r.substitutions; total.deletions += r.deletions
        total.insertions += r.insertions; total.reference_length += r.reference_length
    return total

def accuracy(reference: str, hypothesis: str) -> float:
    return max(0.0, 1.0 - word_error_rate(reference, hypothesis).rate)

def format_alignment(reference: str, hypothesis: str) -> str:
    result = word_error_rate(reference, hypothesis)
    lines = []
    for op, ref, hyp in result.alignment:
        if op == "ok": lines.append(f"  {ref}")
        elif op == "sub": lines.append(f"S {ref} -> {hyp}")
        elif op == "del": lines.append(f"D {ref}")
        else: lines.append(f"I {hyp}")
    return "\n".join(lines)

def confusion_counts(pairs):
    confusions = {}
    for ref, hyp in pairs:
        for op, r, h in word_error_rate(ref, hyp).alignment:
            if op == "sub": confusions[(r, h)] = confusions.get((r, h), 0) + 1
    return dict(sorted(confusions.items(), key=lambda kv: -kv[1]))
