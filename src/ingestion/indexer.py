from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.ingestion.chunker import Chunk
from src.rag.embeddings import EmbeddingProvider


class QdrantIndexer:
    """Embeds chunks in batches and upserts them idempotently into Qdrant."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedder: EmbeddingProvider,
        batch_size: int = 64,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
        self.batch_size = batch_size

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.dim,
                    distance=Distance.COSINE,
                ),
            )

    def index_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        self.ensure_collection()
        total_indexed = 0

        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            vectors = self.embedder.embed_texts([c.content for c in batch])

            points = [
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vector,
                    payload={
                        "content": chunk.content,
                        "source": chunk.source,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]

            self.client.upsert(collection_name=self.collection_name, points=points)
            total_indexed += len(points)

        return total_indexed
