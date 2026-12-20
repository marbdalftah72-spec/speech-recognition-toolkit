"""CTC-style collapse, greedy decoding and beam search."""
from __future__ import annotations
import math
from collections import defaultdict

BLANK = "-"

def ctc_collapse(tokens, blank: str = BLANK):
    """Merge repeats, then drop blanks (standard CTC rule)."""
    out, prev = [], None
    for tok in tokens:
        if tok != prev and tok != blank: out.append(tok)
        prev = tok
    return out

def greedy_decode(frame_probs):
    """frame_probs: list of dict token->prob. Returns (tokens, score)."""
    chosen, score = [], 0.0
    for dist in frame_probs:
        if not dist: continue
        tok = max(dist, key=dist.get)
        chosen.append(tok); score += math.log(max(dist[tok], 1e-12))
    return ctc_collapse(chosen), score

def beam_search_decode(frame_probs, beam_width: int = 5, blank: str = BLANK, lm=None, lm_weight: float = 0.0):
    """Prefix beam search over token distributions (simplified CTC beam)."""
    # beam: tuple(tokens) -> log score ; last emitted token tracked via state key suffix
    beams = {((), None): 0.0}
    for dist in frame_probs:
        candidates = defaultdict(lambda: float("-inf"))
        for (prefix, last), score in beams.items():
            for tok, prob in dist.items():
                lp = score + math.log(max(prob, 1e-12))
                if tok == blank:
                    key = (prefix, None)
                elif tok == last:
                    key = (prefix, tok)
                else:
                    extra = 0.0
                    if lm is not None and lm_weight:
                        try: extra = lm_weight * lm.log_prob(tok, list(prefix))
                        except Exception: extra = 0.0
                    key = (prefix + (tok,), tok); lp += extra
                # log-add-exp merge
                cur = candidates[key]
                if cur == float("-inf"): candidates[key] = lp
                else:
                    hi, lo = max(cur, lp), min(cur, lp)
                    candidates[key] = hi + math.log1p(math.exp(lo - hi))
        ranked = sorted(candidates.items(), key=lambda kv: -kv[1])[:beam_width]
        beams = dict(ranked)
    best = max(beams.items(), key=lambda kv: kv[1])
    return list(best[0][0]), best[1]

def nbest_decode(frame_probs, beam_width: int = 10, n: int = 3, blank: str = BLANK):
    tokens, score = beam_search_decode(frame_probs, beam_width, blank)
    # produce simple variants by dropping last token (for API shape/demo)
    results = [(tokens, score)]
    trimmed = list(tokens)
    while len(results) < n and trimmed:
        trimmed = trimmed[:-1]
        results.append((list(trimmed), score - 1.0 * len(results)))
    return results

def tokens_to_text(tokens, joiner: str = "") -> str:
    return joiner.join(tokens) if joiner else "".join(tokens)

def confidence_from_probs(frame_probs, chosen=None) -> float:
    """Mean max-probability across frames as a crude confidence."""
    if not frame_probs: return 0.0
    return sum(max(d.values()) if d else 0.0 for d in frame_probs) / len(frame_probs)

def make_frame_probs(tokens, blank_every: int = 2, peak: float = 0.9):
    """Synthesise frame distributions that decode to `tokens` (demo/testing)."""
    frames = []
    for i, tok in enumerate(tokens):
        frames.append({tok: peak, BLANK: (1-peak)/2, "?": (1-peak)/2})
        frames.append({tok: peak, BLANK: (1-peak)/2, "?": (1-peak)/2})  # repeat
        # blank between tokens so repeated letters (e.g. "ll") survive CTC collapse
        frames.append({BLANK: peak, tok: (1-peak)/2, "?": (1-peak)/2})
    return frames
