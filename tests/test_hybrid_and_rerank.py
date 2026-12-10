from qdrant_client import QdrantClient

from src.ingestion.chunker import RecursiveChunker
from src.ingestion.indexer import QdrantIndexer
from src.ingestion.loader import Document
from src.rag.reranker import LexicalCrossReranker
from src.rag.retriever import QdrantRetriever
from src.rag.schemas import RetrievedChunk


class UniformDenseEmbedder:
    """Returns identical dense vectors so only sparse BM25 + RRF can differentiate chunks."""

    dim = 16

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0] + [0.0] * (self.dim - 1)


def test_hybrid_search_recovers_exact_error_code_over_dense_only() -> None:
    client = QdrantClient(":memory:")
    embedder = UniformDenseEmbedder()
    indexer = QdrantIndexer(client=client, collection_name="hybrid_docs", embedder=embedder)

    docs = [
        Document(content="General gateway overview and deployment notes.", source="overview.md"),
        Document(content="Authentication uses short-lived bearer tokens.", source="auth.md"),
        Document(
            content="Error ERR-4092 is raised when Redis rate-limit quota is exhausted.",
            source="errors.md",
        ),
    ]
    chunks = RecursiveChunker(chunk_size=300, chunk_overlap=20).chunk_documents(docs)
    indexer.index_chunks(chunks)

    retriever = QdrantRetriever(
        client=client,
        collection_name="hybrid_docs",
        embedder=embedder,
        default_top_k=3,
        min_score=0.0,
    )
    hits = retriever.retrieve("ERR-4092")

    assert len(hits) >= 1
    assert hits[0].source == "errors.md"


def test_lexical_cross_reranker_promotes_exact_match_and_slices_top_n() -> None:
    candidates = [
        RetrievedChunk(
            chunk_id="id-1",
            content="General system architecture overview.",
            source="overview.md",
            chunk_index=0,
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="id-2",
            content="Quota configuration is stored in Redis.",
            source="redis.md",
            chunk_index=0,
            score=0.7,
        ),
        RetrievedChunk(
            chunk_id="id-3",
            content="Error ERR-4092 triggers when client quota is exceeded.",
            source="errors.md",
            chunk_index=0,
            score=0.5,
        ),
    ]

    reranked = LexicalCrossReranker().rerank(
        query="ERR-4092 quota",
        chunks=candidates,
        top_n=2,
    )

    assert len(reranked) == 2
    assert reranked[0].chunk_id == "id-3"
    assert reranked[0].score > reranked[1].score
