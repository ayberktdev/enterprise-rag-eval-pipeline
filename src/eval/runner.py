import argparse
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from src.config import Settings
from src.eval.evaluator import RAGEvaluator, load_golden_dataset
from src.ingestion.chunker import RecursiveChunker
from src.ingestion.indexer import QdrantIndexer
from src.ingestion.loader import load_documents
from src.rag.embeddings import MockEmbeddingProvider
from src.rag.generator import GroundedGenerator, MockLLMProvider
from src.rag.reranker import LexicalCrossReranker
from src.rag.retriever import QdrantRetriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG regression evaluation gate.")
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/golden_dataset.json"))
    parser.add_argument("--docs", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--min-hit-rate", type=float, default=0.85)
    parser.add_argument("--min-context-precision", type=float, default=0.60)
    parser.add_argument("--min-grounding", type=float, default=0.85)
    parser.add_argument("--min-faithfulness", type=float, default=0.70)
    parser.add_argument("--min-relevance", type=float, default=0.70)
    args = parser.parse_args()

    settings = Settings(
        chunk_size=350,
        chunk_overlap=50,
        top_k=10,
        rerank_top_n=3,
        min_score=0.2,
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dim=256,
    )

    client = QdrantClient(":memory:")
    embedder = MockEmbeddingProvider(dim=settings.embedding_dim)
    docs = load_documents(args.docs)
    chunks = RecursiveChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    ).chunk_documents(docs)

    QdrantIndexer(client=client, collection_name="ci_eval", embedder=embedder).index_chunks(chunks)
    retriever = QdrantRetriever(
        client=client,
        collection_name="ci_eval",
        embedder=embedder,
        default_top_k=settings.top_k,
        min_score=settings.min_score,
    )

    cases = load_golden_dataset(args.dataset)
    report = RAGEvaluator(
        settings=settings,
        retriever=retriever,
        reranker=LexicalCrossReranker(),
        generator=GroundedGenerator(llm=MockLLMProvider()),
    ).evaluate(cases)

    RAGEvaluator.save_report(report, args.output_dir)
    print(report.to_markdown())

    failures: list[str] = []
    if report.retrieval_hit_rate < args.min_hit_rate:
        failures.append(f"retrieval_hit_rate {report.retrieval_hit_rate} < {args.min_hit_rate}")
    if report.avg_context_precision < args.min_context_precision:
        failures.append(
            f"avg_context_precision {report.avg_context_precision} < {args.min_context_precision}"
        )
    if report.grounding_accuracy < args.min_grounding:
        failures.append(f"grounding_accuracy {report.grounding_accuracy} < {args.min_grounding}")
    if report.avg_faithfulness < args.min_faithfulness:
        failures.append(f"avg_faithfulness {report.avg_faithfulness} < {args.min_faithfulness}")
    if report.avg_answer_relevance < args.min_relevance:
        failures.append(
            f"avg_answer_relevance {report.avg_answer_relevance} < {args.min_relevance}"
        )

    if failures:
        print("Regression eval gate FAILED:", "; ".join(failures), file=sys.stderr)
        return 1

    print("Regression eval gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
