import re
from typing import Protocol

from src.config import Settings
from src.rag.schemas import RetrievedChunk
from src.rag.sparse import BM25HashSparseEncoder


class RerankerProvider(Protocol):
    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]: ...


class NoOpReranker:
    """Pass-through reranker that preserves retrieval order and slices top_n."""

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        return chunks[:top_n]


class LexicalCrossReranker:
    """Deterministic cross-signal reranker combining term overlap, exact codes, and RRF rank."""

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

    def _tokenize(self, text: str) -> list[str]:
        return [
            t
            for t in self.TOKEN_PATTERN.findall(text.lower())
            if t not in BM25HashSparseEncoder.STOPWORDS
        ]

    def _score_pair(self, query_tokens: list[str], chunk: RetrievedChunk, rank_idx: int) -> float:
        if not query_tokens:
            return chunk.score

        chunk_tokens = set(self._tokenize(chunk.content))
        unique_query = set(query_tokens)
        overlap = unique_query & chunk_tokens
        coverage = len(overlap) / len(unique_query)

        # Extra boost for exact alphanumeric/hyphenated identifiers (e.g. ERR-4092, HTTP 429)
        code_hits = sum(1 for tok in overlap if any(ch.isdigit() for ch in tok) or "-" in tok)
        code_bonus = 0.25 * code_hits
        rank_prior = 0.1 / (rank_idx + 1)

        return round(coverage + code_bonus + rank_prior, 6)

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not chunks:
            return []

        query_tokens = self._tokenize(query)
        rescored = [
            chunk.model_copy(update={"score": self._score_pair(query_tokens, chunk, idx)})
            for idx, chunk in enumerate(chunks)
        ]
        rescored.sort(key=lambda c: c.score, reverse=True)
        return rescored[:top_n]


def build_reranker_provider(settings: Settings) -> RerankerProvider:
    if settings.reranker_provider == "none":
        return NoOpReranker()
    if settings.reranker_provider == "lexical":
        return LexicalCrossReranker()
    raise ValueError(f"Unsupported reranker provider: {settings.reranker_provider}")
