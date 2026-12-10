import hashlib
import math
import re
from collections import Counter
from typing import Protocol

from qdrant_client.models import SparseVector


class SparseEncoder(Protocol):
    def encode_texts(self, texts: list[str]) -> list[SparseVector]: ...

    def encode_query(self, query: str) -> SparseVector: ...


class BM25HashSparseEncoder:
    """Deterministic BM25-TF sparse encoder compatible with Qdrant Modifier.IDF."""

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
    STOPWORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "for",
            "from",
            "how",
            "in",
            "is",
            "it",
            "of",
            "on",
            "or",
            "that",
            "the",
            "to",
            "what",
            "when",
            "where",
            "which",
            "who",
            "why",
            "with",
        }
    )

    def __init__(self, k1: float = 1.5, b: float = 0.75, avg_doc_len: float = 100.0) -> None:
        self.k1 = k1
        self.b = b
        self.avg_doc_len = avg_doc_len

    def _hash_token(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        # Positive 31-bit index for Qdrant sparse vector compatibility
        return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF

    def _encode_one(self, text: str, is_query: bool = False) -> SparseVector:
        tokens = [t for t in self.TOKEN_PATTERN.findall(text.lower()) if t not in self.STOPWORDS]
        if not tokens:
            return SparseVector(indices=[], values=[])

        counts = Counter(tokens)
        doc_len = len(tokens)
        index_weights: dict[int, float] = {}

        for token, tf in counts.items():
            idx = self._hash_token(token)
            if is_query:
                weight = 1.0 + math.log(tf)
            else:
                norm_len = 1.0 - self.b + self.b * (doc_len / self.avg_doc_len)
                weight = (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_len)
            index_weights[idx] = index_weights.get(idx, 0.0) + weight

        sorted_items = sorted(index_weights.items())
        return SparseVector(
            indices=[idx for idx, _ in sorted_items],
            values=[float(val) for _, val in sorted_items],
        )

    def encode_texts(self, texts: list[str]) -> list[SparseVector]:
        return [self._encode_one(text, is_query=False) for text in texts]

    def encode_query(self, query: str) -> SparseVector:
        return self._encode_one(query, is_query=True)
