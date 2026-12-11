from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Prefetch,
)

from src.rag.embeddings import EmbeddingProvider
from src.rag.schemas import RetrievedChunk
from src.rag.sparse import BM25HashSparseEncoder, SparseEncoder


class QdrantRetriever:
    """Retrieves chunks using Hybrid Search (Dense + Sparse RRF) with optional filtering."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedder: EmbeddingProvider,
        sparse_encoder: SparseEncoder | None = None,
        default_top_k: int = 10,
        min_score: float = 0.25,
        enable_sparse: bool = True,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder or BM25HashSparseEncoder()
        self.default_top_k = default_top_k
        self.min_score = min_score
        self.enable_sparse = enable_sparse

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []

        limit = top_k or self.default_top_k
        dense_vector = self.embedder.embed_query(query)
        sparse_vector = self.sparse_encoder.encode_query(query)

        qdrant_filter = None
        if source_filter:
            qdrant_filter = Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source_filter))]
            )

        prefetches = [
            Prefetch(
                query=dense_vector,
                using="dense",
                limit=limit,
                score_threshold=self.min_score,
                filter=qdrant_filter,
            )
        ]

        if self.enable_sparse and sparse_vector.indices:
            prefetches.append(
                Prefetch(
                    query=sparse_vector,
                    using="sparse",
                    limit=limit,
                    filter=qdrant_filter,
                )
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        chunks: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    content=str(payload.get("content", "")),
                    source=str(payload.get("source", "unknown")),
                    page=payload.get("page"),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    score=float(point.score),
                )
            )
        return chunks
