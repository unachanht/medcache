"""Small retrieval primitives used by the reproduction pipeline."""

from __future__ import annotations

import math
import re


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class _BM25:
    """Minimal Okapi BM25 implementation (k1=1.5, b=0.75)."""

    def __init__(
        self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75
    ):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.n_docs = len(docs)
        self.avg_length = max(
            sum(len(doc) for doc in docs) / max(self.n_docs, 1), 1.0
        )
        document_frequency: dict[str, int] = {}
        self.term_frequency: list[dict[str, int]] = []
        for doc in docs:
            counts: dict[str, int] = {}
            for token in doc:
                counts[token] = counts.get(token, 0) + 1
            self.term_frequency.append(counts)
            for token in counts:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        self.idf = {
            token: math.log(
                (self.n_docs - count + 0.5) / (count + 0.5) + 1.0
            )
            for token, count in document_frequency.items()
        }

    def top_k(self, query: str, k: int) -> list[int]:
        query_tokens = _tokenize(query)
        scores = []
        for index, counts in enumerate(self.term_frequency):
            document_length = len(self.docs[index])
            score = 0.0
            for token in query_tokens:
                frequency = counts.get(token)
                if frequency is None:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * document_length / self.avg_length
                )
                score += self.idf.get(token, 0.0) * (
                    frequency * (self.k1 + 1)
                ) / denominator
            scores.append((index, score))
        scores.sort(key=lambda item: -item[1])
        return [index for index, _ in scores[:k]]
