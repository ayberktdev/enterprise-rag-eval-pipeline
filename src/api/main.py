from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.indexer import QdrantIndexer
from src.ingestion.loader import load_documents
from src.observability.tracer import (
    CompositeTraceRecorder,
    QueryTrace,
    StepTimer,
    build_trace_recorder,
    estimate_cost_usd,
    estimate_tokens,
)
from src.rag.cache import QueryCache
from src.rag.embeddings import EmbeddingProvider, build_embedding_provider
from src.rag.generator import GroundedGenerator, build_llm_provider
from src.rag.guardrails import INJECTION_BLOCK_MESSAGE, PromptInjectionGuard
from src.rag.reranker import RerankerProvider, build_reranker_provider
from src.rag.retriever import QdrantRetriever
from src.rag.schemas import AnswerResponse, IngestRequest, IngestResponse, QueryRequest

app = FastAPI(
    title="Enterprise RAG Eval Pipeline",
    version="0.1.0",
    description=(
        "Production-grade RAG service with Qdrant, strict grounding, "
        "and Pydantic structured outputs."
    ),
)


@lru_cache
def _cached_qdrant_client(url: str) -> QdrantClient:
    return QdrantClient(url=url)


def get_reranker(
    settings: Annotated[Settings, Depends(get_settings)],
) -> RerankerProvider:
    return build_reranker_provider(settings)


def get_qdrant_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> QdrantClient:
    return _cached_qdrant_client(settings.qdrant_url)


def get_embedder(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingProvider:
    return build_embedding_provider(settings)


def get_indexer(
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[QdrantClient, Depends(get_qdrant_client)],
    embedder: Annotated[EmbeddingProvider, Depends(get_embedder)],
) -> QdrantIndexer:
    return QdrantIndexer(
        client=client,
        collection_name=settings.qdrant_collection,
        embedder=embedder,
    )


def get_retriever(
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[QdrantClient, Depends(get_qdrant_client)],
    embedder: Annotated[EmbeddingProvider, Depends(get_embedder)],
) -> QdrantRetriever:
    return QdrantRetriever(
        client=client,
        collection_name=settings.qdrant_collection,
        embedder=embedder,
        default_top_k=settings.top_k,
        min_score=settings.min_score,
    )


def get_generator(
    settings: Annotated[Settings, Depends(get_settings)],
) -> GroundedGenerator:
    return GroundedGenerator(llm=build_llm_provider(settings))


def get_guardrail() -> PromptInjectionGuard:
    return PromptInjectionGuard()


@lru_cache
def _cached_trace_recorder(
    public_key: str,
    secret_key: str,
    host: str,
) -> CompositeTraceRecorder:
    return build_trace_recorder(
        Settings(
            langfuse_public_key=public_key or None,
            langfuse_secret_key=secret_key or None,
            langfuse_host=host,
        )
    )


def get_trace_recorder(
    settings: Annotated[Settings, Depends(get_settings)],
) -> CompositeTraceRecorder:
    pub = settings.langfuse_public_key.get_secret_value() if settings.langfuse_public_key else ""
    sec = settings.langfuse_secret_key.get_secret_value() if settings.langfuse_secret_key else ""
    return _cached_trace_recorder(pub, sec, settings.langfuse_host)


@lru_cache
def _cached_query_cache(ttl_seconds: int, max_size: int) -> QueryCache:
    return QueryCache(ttl_seconds=ttl_seconds, max_size=max_size)


def get_query_cache(
    settings: Annotated[Settings, Depends(get_settings)],
) -> QueryCache:
    return _cached_query_cache(settings.cache_ttl_seconds, settings.cache_max_size)


@app.get("/health")
def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[QdrantClient, Depends(get_qdrant_client)],
) -> dict[str, object]:
    qdrant_ok = True
    try:
        client.get_collections()
    except Exception:
        qdrant_ok = False

    return {
        "status": "ok" if qdrant_ok else "degraded",
        "qdrant_connected": qdrant_ok,
        "environment": settings.environment,
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "reranker_provider": settings.reranker_provider,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(
    request: IngestRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    indexer: Annotated[QdrantIndexer, Depends(get_indexer)],
    cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> IngestResponse:
    target_path = Path(request.path)
    try:
        documents = load_documents(target_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    chunker = RecursiveChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = chunker.chunk_documents(documents)
    indexed_count = indexer.index_chunks(chunks)
    cache.clear()

    return IngestResponse(
        documents_loaded=len(documents),
        chunks_indexed=indexed_count,
        collection=settings.qdrant_collection,
    )


@app.post("/query", response_model=AnswerResponse)
def query_rag(
    request: QueryRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    retriever: Annotated[QdrantRetriever, Depends(get_retriever)],
    reranker: Annotated[RerankerProvider, Depends(get_reranker)],
    generator: Annotated[GroundedGenerator, Depends(get_generator)],
    guardrail: Annotated[PromptInjectionGuard, Depends(get_guardrail)],
    recorder: Annotated[CompositeTraceRecorder, Depends(get_trace_recorder)],
    cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> AnswerResponse:
    with StepTimer() as total_timer:
        guard_result = guardrail.inspect(request.question)
        if not guard_result.allowed:
            recorder.export(
                QueryTrace(
                    question=request.question,
                    llm_model=settings.llm_model,
                    total_ms=total_timer.elapsed_ms,
                    grounded=False,
                    blocked_by_guardrail=True,
                    guardrail_rule=guard_result.matched_rule,
                )
            )
            return AnswerResponse(
                answer=INJECTION_BLOCK_MESSAGE,
                citations=[],
                grounded=False,
            )

        cached = cache.get(
            request.question,
            source_filter=request.source_filter,
            top_k=request.top_k,
        )
        if cached is not None:
            recorder.export(
                QueryTrace(
                    question=request.question,
                    llm_model=settings.llm_model,
                    total_ms=total_timer.elapsed_ms,
                    grounded=cached.grounded,
                    cache_hit=True,
                )
            )
            return cached

        with StepTimer() as retrieval_timer:
            candidates = retriever.retrieve(
                query=request.question,
                top_k=request.top_k,
                source_filter=request.source_filter,
            )

        with StepTimer() as rerank_timer:
            reranked = reranker.rerank(
                query=request.question,
                chunks=candidates,
                top_n=settings.rerank_top_n,
            )

        with StepTimer() as generation_timer:
            answer = generator.generate(question=request.question, chunks=reranked)

    cache.set(
        request.question,
        answer,
        source_filter=request.source_filter,
        top_k=request.top_k,
    )

    prompt_text = request.question + " " + " ".join(c.content for c in reranked)
    prompt_tokens = estimate_tokens(prompt_text)
    completion_tokens = estimate_tokens(answer.answer)

    recorder.export(
        QueryTrace(
            question=request.question,
            llm_model=settings.llm_model,
            retrieval_ms=retrieval_timer.elapsed_ms,
            rerank_ms=rerank_timer.elapsed_ms,
            generation_ms=generation_timer.elapsed_ms,
            total_ms=total_timer.elapsed_ms,
            retrieved_count=len(candidates),
            reranked_count=len(reranked),
            prompt_tokens_est=prompt_tokens,
            completion_tokens_est=completion_tokens,
            estimated_cost_usd=estimate_cost_usd(prompt_tokens, completion_tokens),
            grounded=answer.grounded,
        )
    )
    return answer


@app.get("/traces", response_model=list[QueryTrace])
def list_recent_traces(
    recorder: Annotated[CompositeTraceRecorder, Depends(get_trace_recorder)],
    limit: int = 20,
) -> list[QueryTrace]:
    return recorder.recent(limit=limit)
