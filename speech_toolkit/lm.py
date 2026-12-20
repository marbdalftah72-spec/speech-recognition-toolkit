"""N-gram language model with add-k smoothing."""
from __future__ import annotations
import math, random
from collections import Counter, defaultdict

class NGramLM:
    def __init__(self, order: int = 2, k: float = 0.1):
        if order < 1: raise ValueError("order must be >= 1")
        self.order, self.k = order, k
        self.counts = defaultdict(Counter)      # context tuple -> Counter(word)
        self.context_counts = Counter()
        self.vocab = set()
    def _pad(self, tokens):
        return ["<s>"] * (self.order - 1) + list(tokens) + ["</s>"]
    def train(self, sentences):
        for sentence in sentences:
            tokens = sentence.split() if isinstance(sentence, str) else list(sentence)
            padded = self._pad(tokens)
            self.vocab.update(tokens); self.vocab.add("</s>")
            for i in range(self.order - 1, len(padded)):
                ctx = tuple(padded[i-(self.order-1):i]) if self.order > 1 else ()
                self.counts[ctx][padded[i]] += 1
                self.context_counts[ctx] += 1
        return self
    def prob(self, word: str, context=()) -> float:
        ctx = tuple(context[-(self.order-1):]) if self.order > 1 else ()
        if self.order > 1 and len(ctx) < self.order - 1:
            ctx = ("<s>",) * (self.order - 1 - len(ctx)) + ctx
        vocab_size = max(1, len(self.vocab) + 1)  # +1 for <unk>
        count = self.counts.get(ctx, Counter()).get(word, 0)
        total = self.context_counts.get(ctx, 0)
        return (count + self.k) / (total + self.k * vocab_size)
    def log_prob(self, word, context=()) -> float:
        return math.log(max(self.prob(word, context), 1e-12))
    def score_sentence(self, sentence) -> float:
        tokens = sentence.split() if isinstance(sentence, str) else list(sentence)
        padded = self._pad(tokens); total = 0.0
        for i in range(self.order - 1, len(padded)):
            ctx = tuple(padded[i-(self.order-1):i]) if self.order > 1 else ()
            total += self.log_prob(padded[i], ctx)
        return total
    def perplexity(self, sentences) -> float:
        total_log, total_tokens = 0.0, 0
        for s in sentences:
            tokens = s.split() if isinstance(s, str) else list(s)
            total_log += self.score_sentence(tokens); total_tokens += len(tokens) + 1
        if total_tokens == 0: return float("inf")
        return math.exp(-total_log / total_tokens)
    def predict_next(self, context=(), top_n: int = 5):
        words = sorted(self.vocab)
        scored = sorted(((w, self.prob(w, context)) for w in words), key=lambda x: -x[1])
        return scored[:top_n]
    def generate(self, max_tokens: int = 20, seed: int = 0) -> str:
        rng = random.Random(seed); context = ["<s>"] * (self.order - 1); out = []
        for _ in range(max_tokens):
            cands = self.predict_next(context, top_n=10)
            if not cands: break
            words, weights = zip(*cands)
            word = rng.choices(words, weights=weights, k=1)[0]
            if word == "</s>": break
            out.append(word); context.append(word)
        return " ".join(out)
    def to_dict(self):
        return {"order": self.order, "k": self.k, "vocab": sorted(self.vocab),
                "counts": {" ".join(ctx): dict(c) for ctx, c in self.counts.items()}}
    @classmethod
    def from_dict(cls, data):
        lm = cls(data["order"], data["k"]); lm.vocab = set(data["vocab"])
        for ctx_str, counter in data["counts"].items():
            ctx = tuple(ctx_str.split()) if ctx_str else ()
            lm.counts[ctx] = Counter(counter); lm.context_counts[ctx] = sum(counter.values())
        return lm
