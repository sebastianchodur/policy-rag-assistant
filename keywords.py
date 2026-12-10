"""
Keyword search (BM25) and its combination with the vector search.

Slovak changes word endings (zmluva, zmluvy, zmluvu), so words are compared
without accents and by their first 5 letters. With tens of chunks the score is
computed in memory on every question; no extra index is needed.
"""

import math
import re
import unicodedata

PREFIX = 5
K1, B = 1.5, 0.75     # usual BM25 constants
RRF_K = 60            # usual constant of reciprocal rank fusion


def stems(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [w[:PREFIX] for w in re.findall(r"[a-z0-9]+", plain) if len(w) > 2]


def bm25(question: str, texts: list[str]) -> list[float]:
    """One score per text: rare words count more, repeated words and long texts less."""
    docs = [stems(t) for t in texts]
    average = sum(map(len, docs)) / max(len(docs), 1)
    scores = [0.0] * len(docs)
    for word in set(stems(question)):
        containing = sum(word in d for d in docs)
        if not containing:
            continue
        idf = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for i, d in enumerate(docs):
            n = d.count(word)
            scores[i] += idf * n * (K1 + 1) / (n + K1 * (1 - B + B * len(d) / average))
    return scores


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: joins rankings by position, so their scores need not be comparable."""
    points: dict[int, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, 1):
            points[item] = points.get(item, 0) + 1 / (RRF_K + position)
    return sorted(points, key=lambda i: -points[i])
