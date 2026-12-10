import asyncio

from qdrant_client import QdrantClient

from src.config import Settings
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.indexer import QdrantIndexer
from src.ingestion.loader import Document
from src.mcp.server import execute_search, mcp, run_with_retry_and_timeout
from src.rag.embeddings import MockEmbeddingProvider
from src.rag.generator import GroundedGenerator, MockLLMProvider
from src.rag.reranker import LexicalCrossReranker
from src.rag.retriever import QdrantRetriever


def test_mcp_tool_registration_and_execute_search() -> None:
    tools = asyncio.run(mcp.list_tools())
    assert "search_knowledge_base" in [t.name for t in tools]

    client = QdrantClient(":memory:")
    embedder = MockEmbeddingProvider(dim=128)
    indexer = QdrantIndexer(client=client, collection_name="mcp_docs", embedder=embedder)
    docs = [
        Document(
            content="Error ERR-4092 occurs when API token bucket quota is exceeded.",
            source="errors.md",
        )
    ]
    chunks = RecursiveChunker(chunk_size=300, chunk_overlap=20).chunk_documents(docs)
    indexer.index_chunks(chunks)

    retriever = QdrantRetriever(
        client=client,
        collection_name="mcp_docs",
        embedder=embedder,
        default_top_k=5,
        min_score=0.1,
    )
    settings = Settings(rerank_top_n=2, llm_provider="mock", embedding_provider="mock")

    result = execute_search(
        question="ERR-4092 quota",
        settings=settings,
        retriever=retriever,
        reranker=LexicalCrossReranker(),
        generator=GroundedGenerator(llm=MockLLMProvider()),
    )

    assert result["grounded"] is True
    assert len(result["citations"]) == 1
    assert result["citations"][0]["source"] == "errors.md"


def test_mcp_retry_and_graceful_error_handling() -> None:
    attempts = {"count": 0}

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("transient Qdrant hiccup")
        return "ok"

    assert run_with_retry_and_timeout(flaky_call, max_retries=2, backoff_seconds=0.01) == "ok"
    assert attempts["count"] == 2

    class BrokenRetriever:
        def retrieve(self, query: str, top_k: int | None = None, source_filter: str | None = None):
            raise ConnectionError("Qdrant unreachable")

    result = execute_search(
        question="Any question?",
        retriever=BrokenRetriever(),  # type: ignore[arg-type]
        reranker=LexicalCrossReranker(),
        generator=GroundedGenerator(llm=MockLLMProvider()),
        max_retries=1,
    )

    assert result["grounded"] is False
    assert result["citations"] == []
    assert "Qdrant unreachable" in result["error"]
