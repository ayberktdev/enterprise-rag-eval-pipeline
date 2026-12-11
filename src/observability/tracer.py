import logging
import time
import uuid
from collections import deque
from typing import Protocol

from pydantic import BaseModel, Field

logger = logging.getLogger("rag.observability")


class QueryTrace(BaseModel):
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    retrieved_count: int = 0
    reranked_count: int = 0
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    estimated_cost_usd: float = 0.0
    grounded: bool = False
    blocked_by_guardrail: bool = False
    guardrail_rule: str | None = None


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    # Approximate blended rate ($0.10 / 1M input, $0.40 / 1M output)
    cost = (prompt_tokens * 0.10 + completion_tokens * 0.40) / 1_000_000
    return round(cost, 8)


class StepTimer:
    """Context manager measuring elapsed wall time in milliseconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "StepTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed_ms = round((time.perf_counter() - self._start) * 1000.0, 3)


class TraceExporter(Protocol):
    def export(self, trace: QueryTrace) -> None: ...


class InMemoryTraceRecorder:
    """Logs structured JSON traces and retains recent traces in memory."""

    def __init__(self, max_entries: int = 200) -> None:
        self._traces: deque[QueryTrace] = deque(maxlen=max_entries)

    def export(self, trace: QueryTrace) -> None:
        self._traces.append(trace)
        logger.info("rag_query_trace %s", trace.model_dump_json())

    def recent(self, limit: int = 20) -> list[QueryTrace]:
        items = list(self._traces)
        return items[-limit:]

    def clear(self) -> None:
        self._traces.clear()


class LangfuseTraceExporter:
    """Optional Langfuse exporter activated only when Langfuse SDK & keys are configured."""

    def __init__(self, public_key: str, secret_key: str, host: str | None = None) -> None:
        from langfuse import Langfuse

        self._client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)

    def export(self, trace: QueryTrace) -> None:
        self._client.trace(
            id=trace.trace_id,
            name="rag_query",
            input={"question": trace.question},
            output={"grounded": trace.grounded, "blocked": trace.blocked_by_guardrail},
            metadata=trace.model_dump(),
        )
