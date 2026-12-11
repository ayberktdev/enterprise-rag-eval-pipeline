import logging
import time
import uuid
from collections import deque
from typing import Protocol

from pydantic import BaseModel, Field

from src.config import Settings

logger = logging.getLogger("rag.observability")


class QueryTrace(BaseModel):
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    llm_model: str = ""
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
    cache_hit: bool = False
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
    """Langfuse v3 exporter recording root span, retrieval/rerank spans, and LLM generation."""

    def __init__(
        self,
        public_key: str,
        secret_key: str,
        host: str = "https://cloud.langfuse.com",
        client: object | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            from langfuse import Langfuse

            self._client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)

    def export(self, trace: QueryTrace) -> None:
        with self._client.start_as_current_span(  # type: ignore[attr-defined]
            name="rag_query",
            input={"question": trace.question},
            output={"grounded": trace.grounded, "blocked": trace.blocked_by_guardrail},
            metadata=trace.model_dump(),
        ):
            if not trace.blocked_by_guardrail:
                with self._client.start_as_current_span(  # type: ignore[attr-defined]
                    name="retrieval",
                    metadata={
                        "retrieval_ms": trace.retrieval_ms,
                        "retrieved_count": trace.retrieved_count,
                    },
                ):
                    pass

                with self._client.start_as_current_span(  # type: ignore[attr-defined]
                    name="rerank",
                    metadata={
                        "rerank_ms": trace.rerank_ms,
                        "reranked_count": trace.reranked_count,
                    },
                ):
                    pass

                with self._client.start_as_current_generation(  # type: ignore[attr-defined]
                    name="llm_generation",
                    model=trace.llm_model or "unknown",
                    usage_details={
                        "input": trace.prompt_tokens_est,
                        "output": trace.completion_tokens_est,
                    },
                    cost_details={"total": trace.estimated_cost_usd},
                    metadata={"generation_ms": trace.generation_ms, "grounded": trace.grounded},
                ):
                    pass


class CompositeTraceRecorder:
    """Forwards traces to InMemoryTraceRecorder and optional external exporters (fail-open)."""

    def __init__(
        self,
        memory_recorder: InMemoryTraceRecorder | None = None,
        exporters: list[TraceExporter] | None = None,
    ) -> None:
        self.memory_recorder = memory_recorder or InMemoryTraceRecorder()
        self.exporters = exporters or []

    def export(self, trace: QueryTrace) -> None:
        self.memory_recorder.export(trace)
        for exporter in self.exporters:
            try:
                exporter.export(trace)
            except Exception as exc:
                logger.warning("External trace export failed (fail-open): %s", exc)

    def recent(self, limit: int = 20) -> list[QueryTrace]:
        return self.memory_recorder.recent(limit=limit)

    def clear(self) -> None:
        self.memory_recorder.clear()


def build_trace_recorder(settings: Settings) -> CompositeTraceRecorder:
    exporters: list[TraceExporter] = []
    if (
        settings.langfuse_public_key
        and settings.langfuse_secret_key
        and settings.langfuse_public_key.get_secret_value()
        and settings.langfuse_secret_key.get_secret_value()
    ):
        exporters.append(
            LangfuseTraceExporter(
                public_key=settings.langfuse_public_key.get_secret_value(),
                secret_key=settings.langfuse_secret_key.get_secret_value(),
                host=settings.langfuse_host,
            )
        )
    return CompositeTraceRecorder(exporters=exporters)
