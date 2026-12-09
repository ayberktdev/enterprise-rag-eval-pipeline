from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.rag.embeddings import EmbeddingProvider
from src.rag.schemas import RetrievedChunk


class QdrantRetriever:
    """Retrieves relevant chunks from Qdrant with score thresholding and optional filtering."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedder: EmbeddingProvider,
        default_top_k: int = 5,
        min_score: float = 0.25,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
        self.default_top_k = default_top_k
        self.min_score = min_score

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []

        query_vector = self.embedder.embed_query(query)
        qdrant_filter = None
        if source_filter:
            qdrant_filter = Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source_filter))]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k or self.default_top_k,
            score_threshold=self.min_score,
            query_filter=qdrant_filter,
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
