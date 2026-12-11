from typing import Protocol

from src.config import Settings
from src.rag.schemas import AnswerResponse, Citation, RetrievedChunk

INSUFFICIENT_CONTEXT_ANSWER = (
    "The provided documents do not contain sufficient information to answer this question."
)

STRICT_GROUNDING_SYSTEM_PROMPT = """\
You are an enterprise technical documentation assistant operating under STRICT GROUNDING rules.
Rules:
1. Answer ONLY using facts explicitly stated in the provided <context> chunks.
2. NEVER use outside knowledge, assumptions, or extrapolations.
3. Every grounded answer MUST include at least one citation referencing the exact chunk_id,
   source, page, and a short verbatim quote from the supporting chunk.
4. If the provided context does not contain enough information to answer the question reliably,
   set grounded=false, citations=[], and state that the documents lack sufficient information.
5. Always respond in the same language as the user's question.
"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        page_info = f"page={chunk.page}" if chunk.page is not None else "page=N/A"
        blocks.append(
            f"[chunk_id={chunk.chunk_id} | source={chunk.source} | {page_info}]\n{chunk.content}"
        )
    return "<context>\n" + "\n\n---\n\n".join(blocks) + "\n</context>"


class LLMProvider(Protocol):
    def generate_structured(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> AnswerResponse: ...


class MockLLMProvider:
    """Deterministic grounded generator for offline development and automated tests."""

    def generate_structured(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResponse:
        top = chunks[0]
        quote = top.content[:200].strip()
        return AnswerResponse(
            answer=f"Dokümanlara göre ({top.source}): {top.content}",
            citations=[
                Citation(
                    chunk_id=top.chunk_id,
                    source=top.source,
                    page=top.page,
                    quote=quote,
                )
            ],
            grounded=True,
        )


class GeminiLLMProvider:
    def __init__(self, api_key: str, model: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model

    def generate_structured(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResponse:
        from google.genai import types

        user_prompt = f"{format_context(chunks)}\n\nQuestion: {question}"
        response = self._client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_GROUNDING_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=AnswerResponse,
                temperature=0.0,
            ),
        )
        return AnswerResponse.model_validate_json(response.text)


class OpenAILLMProvider:
    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self.model = model

    def generate_structured(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResponse:
        user_prompt = f"{format_context(chunks)}\n\nQuestion: {question}"
        completion = self._client.beta.chat.completions.parse(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": STRICT_GROUNDING_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=AnswerResponse,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            return AnswerResponse(
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                grounded=False,
            )
        return parsed


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        return MockLLMProvider()

    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value():
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.llm_model,
        )

    if settings.llm_provider == "openai":
        if not settings.openai_api_key or not settings.openai_api_key.get_secret_value():
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAILLMProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.llm_model,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


class GroundedGenerator:
    """Applies pre- and post-generation grounding guardrails around any LLMProvider."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResponse:
        # Pre-generation guardrail: never call LLM if no context passed the threshold
        if not chunks:
            return AnswerResponse(
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                grounded=False,
            )

        raw = self.llm.generate_structured(question=question, chunks=chunks)

        if not raw.grounded:
            return AnswerResponse(
                answer=raw.answer,
                citations=[],
                grounded=False,
            )

        # Post-generation guardrail: verify every cited chunk_id actually came from retrieval
        chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
        verified_citations = [
            Citation(
                chunk_id=c.chunk_id,
                source=chunk_map[c.chunk_id].source,
                page=chunk_map[c.chunk_id].page,
                quote=c.quote,
            )
            for c in raw.citations
            if c.chunk_id in chunk_map
        ]

        if not verified_citations:
            return AnswerResponse(
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations=[],
                grounded=False,
            )

        return AnswerResponse(
            answer=raw.answer,
            citations=verified_citations,
            grounded=True,
        )
