import json
import re
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from src.config import Settings
from src.rag.generator import GroundedGenerator
from src.rag.reranker import RerankerProvider
from src.rag.retriever import QdrantRetriever
from src.rag.schemas import AnswerResponse, RetrievedChunk
from src.rag.sparse import BM25HashSparseEncoder


class EvalCase(BaseModel):
    id: str
    question: str
    expected_grounded: bool
    expected_sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)


class JudgeScores(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    reason: str = ""


class EvalCaseResult(BaseModel):
    case_id: str
    question: str
    expected_grounded: bool
    actual_grounded: bool
    grounding_match: bool
    retrieval_hit: bool
    context_precision: float
    faithfulness: float
    answer_relevance: float
    retrieved_sources: list[str]
    reason: str = ""


class EvalReport(BaseModel):
    total_cases: int
    retrieval_hit_rate: float
    avg_context_precision: float
    grounding_accuracy: float
    avg_faithfulness: float
    avg_answer_relevance: float
    results: list[EvalCaseResult]

    def to_markdown(self) -> str:
        lines = [
            "# RAG Evaluation Report",
            "",
            f"- **Total Cases:** {self.total_cases}",
            f"- **Retrieval Hit-Rate:** {self.retrieval_hit_rate:.2%}",
            f"- **Avg Context Precision:** {self.avg_context_precision:.3f}",
            f"- **Grounding Accuracy:** {self.grounding_accuracy:.2%}",
            f"- **Avg Faithfulness:** {self.avg_faithfulness:.3f}",
            f"- **Avg Answer Relevance:** {self.avg_answer_relevance:.3f}",
            "",
            "| Case | Expected | Actual | Hit | Ctx Prec | Faithfulness | Relevance |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.results:
            lines.append(
                f"| {r.case_id} | {r.expected_grounded} | {r.actual_grounded} | "
                f"{'PASS' if r.retrieval_hit else 'FAIL'} | "
                f"{r.context_precision:.2f} | {r.faithfulness:.2f} | {r.answer_relevance:.2f} |"
            )
        return "\n".join(lines) + "\n"


class JudgeProvider(Protocol):
    def score(
        self,
        case: EvalCase,
        answer: AnswerResponse,
        context_chunks: list[RetrievedChunk],
    ) -> JudgeScores: ...


class HeuristicJudge:
    """Deterministic, zero-cost judge for CI and offline regression checks."""

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

    def _tokens(self, text: str) -> set[str]:
        return {
            t
            for t in self.TOKEN_PATTERN.findall(text.lower())
            if t not in BM25HashSparseEncoder.STOPWORDS
        }

    def score(
        self,
        case: EvalCase,
        answer: AnswerResponse,
        context_chunks: list[RetrievedChunk],
    ) -> JudgeScores:
        if not case.expected_grounded:
            if not answer.grounded:
                return JudgeScores(
                    faithfulness=1.0,
                    answer_relevance=1.0,
                    reason="Correctly abstained on out-of-scope question.",
                )
            return JudgeScores(
                faithfulness=0.0,
                answer_relevance=0.0,
                reason="Hallucinated grounded answer for out-of-scope question.",
            )

        if not answer.grounded or not context_chunks:
            return JudgeScores(
                faithfulness=0.0,
                answer_relevance=0.0,
                reason="Failed to produce a grounded answer.",
            )

        context_text = " ".join(c.content for c in context_chunks)
        context_tokens = self._tokens(context_text)
        answer_tokens = self._tokens(answer.answer)

        if not answer_tokens or not context_tokens:
            faithfulness = 0.0
        else:
            # Strip wrapper prefix tokens if mock formatter added filename
            supported = answer_tokens & context_tokens
            faithfulness = min(1.0, round(len(supported) / len(answer_tokens), 4))

        if case.expected_keywords:
            lowered_answer = answer.answer.lower()
            kw_hits = sum(1 for kw in case.expected_keywords if kw.lower() in lowered_answer)
            relevance = round(kw_hits / len(case.expected_keywords), 4)
        else:
            q_tokens = self._tokens(case.question)
            relevance = round(len(q_tokens & answer_tokens) / max(1, len(q_tokens)), 4)

        return JudgeScores(
            faithfulness=faithfulness,
            answer_relevance=relevance,
            reason="Heuristic overlap evaluation.",
        )


class LLMJudge:
    """Optional Gemini LLM-as-a-Judge producing structured faithfulness & relevance scores."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model

    def score(
        self,
        case: EvalCase,
        answer: AnswerResponse,
        context_chunks: list[RetrievedChunk],
    ) -> JudgeScores:
        from google.genai import types

        context = "\n---\n".join(c.content for c in context_chunks)
        prompt = (
            "Evaluate the RAG answer strictly on [0.0, 1.0].\n"
            f"Question: {case.question}\n"
            f"Expected Grounded: {case.expected_grounded}\n"
            f"Actual Grounded: {answer.grounded}\n"
            f"Context:\n{context}\n\n"
            f"Answer:\n{answer.answer}\n\n"
            "Return faithfulness (1.0 if fully supported by context or properly abstained) "
            "and answer_relevance (1.0 if directly addresses the question)."
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JudgeScores,
                temperature=0.0,
            ),
        )
        return JudgeScores.model_validate_json(response.text)


def load_golden_dataset(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


class RAGEvaluator:
    """Runs golden dataset evaluation across retrieval, reranking, and generation."""

    def __init__(
        self,
        settings: Settings,
        retriever: QdrantRetriever,
        reranker: RerankerProvider,
        generator: GroundedGenerator,
        judge: JudgeProvider | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.judge = judge or HeuristicJudge()

    def evaluate(self, cases: list[EvalCase]) -> EvalReport:
        if not cases:
            return EvalReport(
                total_cases=0,
                retrieval_hit_rate=0.0,
                avg_context_precision=0.0,
                grounding_accuracy=0.0,
                avg_faithfulness=0.0,
                avg_answer_relevance=0.0,
                results=[],
            )

        results: list[EvalCaseResult] = []
        positive_total = 0
        positive_hits = 0

        for case in cases:
            candidates = self.retriever.retrieve(case.question, top_k=self.settings.top_k)
            reranked = self.reranker.rerank(
                case.question, candidates, top_n=self.settings.rerank_top_n
            )
            answer = self.generator.generate(case.question, reranked)
            scores = self.judge.score(case, answer, reranked)

            retrieved_sources = list(dict.fromkeys(c.source for c in candidates))
            if case.expected_grounded and case.expected_sources:
                positive_total += 1
                retrieval_hit = any(src in retrieved_sources for src in case.expected_sources)
                if retrieval_hit:
                    positive_hits += 1
                relevant_reranked = sum(1 for c in reranked if c.source in case.expected_sources)
                ctx_precision = (relevant_reranked / len(reranked)) if reranked else 0.0
            else:
                retrieval_hit = not answer.grounded
                ctx_precision = 1.0 if not answer.grounded else 0.0

            results.append(
                EvalCaseResult(
                    case_id=case.id,
                    question=case.question,
                    expected_grounded=case.expected_grounded,
                    actual_grounded=answer.grounded,
                    grounding_match=(answer.grounded == case.expected_grounded),
                    retrieval_hit=retrieval_hit,
                    context_precision=round(ctx_precision, 4),
                    faithfulness=scores.faithfulness,
                    answer_relevance=scores.answer_relevance,
                    retrieved_sources=retrieved_sources,
                    reason=scores.reason,
                )
            )

        n = len(results)
        hit_rate = (positive_hits / positive_total) if positive_total else 1.0
        avg_ctx_prec = sum(r.context_precision for r in results) / n
        grounding_acc = sum(1 for r in results if r.grounding_match) / n
        avg_faith = sum(r.faithfulness for r in results) / n
        avg_rel = sum(r.answer_relevance for r in results) / n

        return EvalReport(
            total_cases=n,
            retrieval_hit_rate=round(hit_rate, 4),
            avg_context_precision=round(avg_ctx_prec, 4),
            grounding_accuracy=round(grounding_acc, 4),
            avg_faithfulness=round(avg_faith, 4),
            avg_answer_relevance=round(avg_rel, 4),
            results=results,
        )

    @staticmethod
    def save_report(report: EvalReport, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "eval_report.json"
        md_path = output_dir / "eval_report.md"
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(report.to_markdown(), encoding="utf-8")
        return json_path, md_path
