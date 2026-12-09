from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from src.ingestion.chunker import RecursiveChunker
from src.ingestion.indexer import QdrantIndexer
from src.ingestion.loader import Document, load_documents
from src.rag.embeddings import MockEmbeddingProvider


def test_load_documents_markdown_and_missing_path(tmp_path: Path) -> None:
    md_file = tmp_path / "guide.md"
    md_file.write_text("# Title\n\nRate limit is 100 requests per minute.", encoding="utf-8")

    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].source == "guide.md"
    assert docs[0].page is None
    assert "100 requests per minute" in docs[0].content

    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "does_not_exist")


def test_recursive_chunker_is_deterministic_and_validates_overlap() -> None:
    doc = Document(
        content=(
            "Paragraph one about Qdrant.\n\n"
            "Paragraph two about strict grounding.\n\n"
            "Paragraph three about FastAPI."
        ),
        source="arch.md",
        page=1,
    )
    chunker = RecursiveChunker(chunk_size=50, chunk_overlap=10)
    first_run = chunker.chunk_documents([doc])
    second_run = chunker.chunk_documents([doc])

    assert len(first_run) >= 2
    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]

    with pytest.raises(ValueError, match="chunk_overlap"):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)


def test_qdrant_indexer_is_idempotent() -> None:
    client = QdrantClient(":memory:")
    embedder = MockEmbeddingProvider(dim=128)
    indexer = QdrantIndexer(client=client, collection_name="test_docs", embedder=embedder)

    docs = [Document(content="Enterprise RAG uses Qdrant for vector search.", source="rag.md")]
    chunks = RecursiveChunker(chunk_size=200, chunk_overlap=20).chunk_documents(docs)

    first_count = indexer.index_chunks(chunks)
    second_count = indexer.index_chunks(chunks)

    assert first_count == len(chunks)
    assert second_count == len(chunks)
    assert client.count("test_docs").count == len(chunks)
