from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

from src.ingestion.chunker import Chunk
from src.rag.embeddings import EmbeddingProvider
from src.rag.sparse import BM25HashSparseEncoder, SparseEncoder


class QdrantIndexer:
    """Embeds chunks into dense + sparse vectors and upserts them idempotently."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedder: EmbeddingProvider,
        sparse_encoder: SparseEncoder | None = None,
        batch_size: int = 64,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder or BM25HashSparseEncoder()
        self.batch_size = batch_size

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(
                        size=self.embedder.dim,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                        modifier=Modifier.IDF,
                    )
                },
            )

    def index_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        self.ensure_collection()
        total_indexed = 0

        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            texts = [c.content for c in batch]
            dense_vectors = self.embedder.embed_texts(texts)
            sparse_vectors = self.sparse_encoder.encode_texts(texts)

            points = [
                PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": sparse_vec,
                    },
                    payload={
                        "content": chunk.content,
                        "source": chunk.source,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk, dense_vec, sparse_vec in zip(
                    batch, dense_vectors, sparse_vectors, strict=True
                )
            ]

            self.client.upsert(collection_name=self.collection_name, points=points)
            total_indexed += len(points)

        return total_indexed
