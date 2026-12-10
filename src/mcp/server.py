import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.rag.embeddings import build_embedding_provider
from src.rag.generator import GroundedGenerator, build_llm_provider
from src.rag.reranker import RerankerProvider, build_reranker_provider
from src.rag.retriever import QdrantRetriever

mcp = FastMCP("enterprise-rag-knowledge-base")


def run_with_retry_and_timeout[T](
    fn: Callable[[], T],
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
    backoff_seconds: float = 0.5,
) -> T:
    """Executes a blocking RAG call with per-attempt timeout and retry backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fn)
            try:
                return future.result(timeout=timeout_seconds)
            except (FuturesTimeoutError, Exception) as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(backoff_seconds * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def execute_search(
    question: str,
    top_k: int | None = None,
    source_filter: str | None = None,
    *,
    settings: Settings | None = None,
    retriever: QdrantRetriever | None = None,
    reranker: RerankerProvider | None = None,
    generator: GroundedGenerator | None = None,
    timeout_seconds: float = 15.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Runs hybrid retrieval + reranking + grounded generation with fault tolerance."""
    cfg = settings or get_settings()
    if retriever is None:
        client = QdrantClient(url=cfg.qdrant_url)
        embedder = build_embedding_provider(cfg)
        retriever = QdrantRetriever(
            client=client,
            collection_name=cfg.qdrant_collection,
            embedder=embedder,
            default_top_k=cfg.top_k,
            min_score=cfg.min_score,
        )
    active_reranker = reranker or build_reranker_provider(cfg)
    active_generator = generator or GroundedGenerator(llm=build_llm_provider(cfg))

    def _run() -> dict[str, Any]:
        candidates = retriever.retrieve(
            query=question,
            top_k=top_k,
            source_filter=source_filter,
        )
        reranked = active_reranker.rerank(
            query=question,
            chunks=candidates,
            top_n=cfg.rerank_top_n,
        )
        answer = active_generator.generate(question=question, chunks=reranked)
        return answer.model_dump()

    try:
        return run_with_retry_and_timeout(
            _run,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
    except Exception as exc:
        return {
            "answer": "Knowledge base search failed after retries.",
            "citations": [],
            "grounded": False,
            "error": str(exc),
        }


@mcp.tool()
def search_knowledge_base(
    question: str,
    top_k: int = 10,
    source_filter: str | None = None,
) -> dict[str, Any]:
    """Search enterprise technical documentation and return a strictly grounded answer."""
    return execute_search(question=question, top_k=top_k, source_filter=source_filter)


if __name__ == "__main__":
    mcp.run()
