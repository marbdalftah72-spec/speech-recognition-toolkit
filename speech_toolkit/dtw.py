"""Dynamic time warping for template-based keyword matching."""
from __future__ import annotations
import math

def euclidean(a, b) -> float:
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))

def dtw_distance(seq_a, seq_b, band: int | None = None):
    """Return (distance, path). Sequences are lists of vectors (or scalars)."""
    def vec(v): return v if isinstance(v, (list, tuple)) else [float(v)]
    a = [vec(v) for v in seq_a]; b = [vec(v) for v in seq_b]
    n, m = len(a), len(b)
    if n == 0 or m == 0: return float("inf"), []
    INF = float("inf")
    cost = [[INF]*(m+1) for _ in range(n+1)]; cost[0][0] = 0.0
    for i in range(1, n+1):
        lo = 1 if band is None else max(1, i-band)
        hi = m if band is None else min(m, i+band)
        for j in range(lo, hi+1):
            d = euclidean(a[i-1], b[j-1])
            cost[i][j] = d + min(cost[i-1][j], cost[i][j-1], cost[i-1][j-1])
    # backtrack
    path, i, j = [], n, m
    while i > 0 and j > 0:
        path.append((i-1, j-1))
        step = min((cost[i-1][j-1], i-1, j-1), (cost[i-1][j], i-1, j), (cost[i][j-1], i, j-1))
        _, i, j = step
    path.reverse()
    return cost[n][m], path

def normalised_dtw(seq_a, seq_b, band=None) -> float:
    dist, path = dtw_distance(seq_a, seq_b, band)
    return dist / max(1, len(path))

class TemplateMatcher:
    """Keyword spotting by nearest template under DTW."""
    def __init__(self): self.templates = {}
    def add_template(self, label: str, features): self.templates[label] = list(features)
    def match(self, features, top_n: int = 3):
        scored = sorted(((label, normalised_dtw(features, tpl))
                         for label, tpl in self.templates.items()), key=lambda x: x[1])
        return scored[:top_n]
    def predict(self, features, threshold: float | None = None):
        ranked = self.match(features, 1)
        if not ranked: return None, float("inf")
        label, dist = ranked[0]
        if threshold is not None and dist > threshold: return None, dist
        return label, dist
    def __len__(self): return len(self.templates)
