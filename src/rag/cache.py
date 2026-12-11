import hashlib
import time
from collections import OrderedDict

from src.rag.schemas import AnswerResponse


class QueryCache:
    """In-memory TTL + LRU query cache with deterministic key normalization."""

    def __init__(self, ttl_seconds: float = 300.0, max_size: int = 512) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._store: OrderedDict[str, tuple[float, AnswerResponse]] = OrderedDict()

    @staticmethod
    def normalize_question(question: str) -> str:
        return " ".join(question.strip().lower().split())

    def _make_key(
        self,
        question: str,
        source_filter: str | None = None,
        top_k: int | None = None,
    ) -> str:
        normalized = self.normalize_question(question)
        raw = f"{normalized}|source={source_filter or ''}|top_k={top_k or ''}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(
        self,
        question: str,
        source_filter: str | None = None,
        top_k: int | None = None,
    ) -> AnswerResponse | None:
        if self.ttl_seconds == 0:
            return None

        key = self._make_key(question, source_filter=source_filter, top_k=top_k)
        entry = self._store.get(key)
        if entry is None:
            return None

        expires_at, response = entry
        if time.monotonic() >= expires_at:
            del self._store[key]
            return None

        self._store.move_to_end(key)
        return response.model_copy(update={"cache_hit": True})

    def set(
        self,
        question: str,
        response: AnswerResponse,
        source_filter: str | None = None,
        top_k: int | None = None,
    ) -> None:
        if self.ttl_seconds == 0:
            return

        key = self._make_key(question, source_filter=source_filter, top_k=top_k)
        expires_at = time.monotonic() + self.ttl_seconds
        self._store[key] = (expires_at, response.model_copy(update={"cache_hit": False}))
        self._store.move_to_end(key)

        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self) -> int:
        cleared = len(self._store)
        self._store.clear()
        return cleared

    def __len__(self) -> int:
        return len(self._store)
