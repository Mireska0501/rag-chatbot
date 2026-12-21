"""TF-IDF retrieval, implemented with the standard library only.

Terms are lowercased word tokens with a small stopword list removed.
Each passage and each query becomes a sparse TF-IDF vector; ranking is
by cosine similarity. No embeddings, no external model, no network.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .chunker import Passage

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the and or of to in on for with by is are was were be been being
    it its this that these those as at from into about after before
    what who when where which how why does do did can could should would
    will shall may might have has had not no yes if then than so such
    per each other another more most some any all both few many much
    i you he she we they them his her their our your my me him us
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class Retriever:
    """Rank passages by TF-IDF cosine similarity to a query."""

    def __init__(self, passages: list[Passage]):
        if not passages:
            raise ValueError("need at least one passage")
        self.passages = passages
        self._doc_tokens = [tokenize(p.text + " " + p.section) for p in passages]
        n_docs = len(passages)
        doc_freq: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            doc_freq.update(set(tokens))
        # Smoothed IDF: a term in every document still carries some weight.
        self._idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }
        self._vectors = [self._vector(tokens) for tokens in self._doc_tokens]
        self._norms = [math.sqrt(sum(v * v for v in vec.values())) for vec in self._vectors]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        return {
            term: (count / len(tokens)) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }

    def search(self, query: str, top: int = 3) -> list[tuple[Passage, float]]:
        """Return the *top* passages with cosine similarity scores (0-1)."""
        if top < 1:
            raise ValueError("top must be at least 1")
        query_vec = self._vector(tokenize(query))
        query_norm = math.sqrt(sum(v * v for v in query_vec.values()))
        if query_norm == 0:
            return []
        scored: list[tuple[Passage, float]] = []
        for passage, vec, norm in zip(self.passages, self._vectors, self._norms):
            if norm == 0:
                continue
            dot = sum(query_vec[t] * vec.get(t, 0.0) for t in query_vec)
            score = dot / (query_norm * norm)
            if score > 0:
                scored.append((passage, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top]
