import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from src.ingestion.chunker import RecursiveChunker
from src.ingestion.indexer import QdrantIndexer
from src.ingestion.loader import Document
from src.rag.embeddings import MockEmbeddingProvider
from src.rag.generator import GroundedGenerator, MockLLMProvider
from src.rag.retriever import QdrantRetriever
from src.rag.schemas import AnswerResponse, Citation, RetrievedChunk


def test_answer_response_enforces_strict_grounding_contract() -> None:
    with pytest.raises(ValidationError):
        AnswerResponse(answer="Claim without evidence", citations=[], grounded=True)

    with pytest.raises(ValidationError):
        AnswerResponse(
            answer="Not grounded but citing anyway",
            citations=[Citation(chunk_id="id-1", source="a.md", quote="snippet")],
            grounded=False,
        )


def test_generator_short_circuits_without_context() -> None:
    generator = GroundedGenerator(llm=MockLLMProvider())
    result = generator.generate(question="What is the SLA?", chunks=[])

    assert result.grounded is False
    assert result.citations == []


def test_generator_rejects_fabricated_citations() -> None:
    class HallucinatingLLM:
        def generate_structured(
            self, question: str, chunks: list[RetrievedChunk]
        ) -> AnswerResponse:
            return AnswerResponse(
                answer="Made up fact.",
                citations=[
                    Citation(chunk_id="non-existent-id", source="fake.pdf", quote="fake quote")
                ],
                grounded=True,
            )

    chunk = RetrievedChunk(
        chunk_id="real-id-1",
        content="Actual content.",
        source="real.md",
        page=None,
        chunk_index=0,
        score=0.9,
    )
    generator = GroundedGenerator(llm=HallucinatingLLM())
    result = generator.generate(question="Tell me something", chunks=[chunk])

    assert result.grounded is False
    assert result.citations == []


def test_retriever_finds_relevant_chunk_and_supports_source_filter() -> None:
    client = QdrantClient(":memory:")
    embedder = MockEmbeddingProvider(dim=256)
    indexer = QdrantIndexer(client=client, collection_name="docs", embedder=embedder)

    docs = [
        Document(content="API rate limit is 100 requests per minute per tenant.", source="api.md"),
        Document(content="Backup retention policy keeps snapshots for 30 days.", source="ops.md"),
    ]
    chunks = RecursiveChunker(chunk_size=300, chunk_overlap=20).chunk_documents(docs)
    indexer.index_chunks(chunks)

    retriever = QdrantRetriever(
        client=client,
        collection_name="docs",
        embedder=embedder,
        default_top_k=3,
        min_score=0.1,
    )

    hits = retriever.retrieve("What is the API rate limit per tenant?")
    assert len(hits) >= 1
    assert hits[0].source == "api.md"

    filtered = retriever.retrieve("retention policy", source_filter="ops.md")
    assert len(filtered) == 1
    assert filtered[0].source == "ops.md"
