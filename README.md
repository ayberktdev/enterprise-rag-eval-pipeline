# enterprise-rag-eval-pipeline

A Qdrant-backed Retrieval-Augmented Generation (RAG) service for technical PDF and Markdown documentation, built with FastAPI, Pydantic v2 structured outputs, and strict grounding guardrails.

## Current Status

**Phase 1 (Complete):**
- Document ingestion pipeline for `.md` and `.pdf` files with page-level metadata
- Recursive text chunking with deterministic `uuid5` IDs for idempotent Qdrant upserts
- Provider-agnostic `EmbeddingProvider` and `LLMProvider` interfaces (`gemini`, `openai`, `mock`)
- Strict grounding contract (`AnswerResponse`: `answer`, `citations`, `grounded`) with pre-generation short-circuiting and post-generation `chunk_id` verification
- FastAPI service (`GET /health`, `POST /ingest`, `POST /query`) with dependency injection
- Automated `ruff` lint/format checks and `pytest` suite via GitHub Actions

**Next (Phase 2):**
- Evaluation harness (`Recall@K`, grounding accuracy, citation precision) against a golden dataset

## Architecture

```text
Offline Ingestion:
  data/*.md, *.pdf -> loader -> RecursiveChunker (uuid5) -> EmbeddingProvider -> QdrantIndexer -> Qdrant

Online Query:
  POST /query -> QdrantRetriever (score_threshold + filter) -> GroundedGenerator -> AnswerResponse
```

### Project Layout

```text
├── .github/workflows/ci.yml   # Ruff lint/format + Pytest CI
├── data/                      # Sample technical documents
├── src/
│   ├── config.py              # pydantic-settings configuration with SecretStr
│   ├── ingestion/
│   │   ├── loader.py          # Markdown & page-aware PDF loader
│   │   ├── chunker.py         # Recursive splitter with overlap & deterministic IDs
│   │   └── indexer.py         # Batched Qdrant collection setup & upsert
│   ├── rag/
│   │   ├── embeddings.py      # Gemini, OpenAI, and deterministic mock embeddings
│   │   ├── retriever.py       # Qdrant query_points with score threshold & source filter
│   │   ├── generator.py       # GroundedGenerator + Gemini/OpenAI/Mock LLM adapters
│   │   └── schemas.py         # Pydantic v2 request/response & grounding validator
│   └── api/
│       └── main.py            # FastAPI endpoints and dependency wiring
├── tests/                     # Unit & FastAPI integration tests (in-memory Qdrant)
├── docker-compose.yml         # Local Qdrant service (v1.13.4)
├── pyproject.toml             # Ruff & Pytest configuration
└── requirements.txt
```

## Quickstart

### 1. Start Qdrant and Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
docker compose up -d
```

### 2. Configure Environment

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Use `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock` for offline testing, or set `gemini` / `openai` with the corresponding API key.

### 3. Run the API

```powershell
uvicorn src.api.main:app --reload
```

Swagger UI is available at `http://localhost:8000/docs`.

### 4. Ingest and Query

```powershell
# Ingest documents from data/
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ingest `
  -ContentType "application/json" `
  -Body '{"path": "data"}'

# Ask a grounded question
$body = @{ question = "Which algorithm is used for rate limiting?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query `
  -ContentType "application/json" `
  -Body $body | ConvertTo-Json -Depth 5
```

Example response:

```json
{
  "answer": "The system uses a token bucket algorithm to control request rates.",
  "citations": [
    {
      "chunk_id": "4e263d2f-7625-5379-ad75-10850011f7aa",
      "source": "sample_architecture.md",
      "page": null,
      "quote": "The system uses a token bucket algorithm to control request rates for each API client."
    }
  ],
  "grounded": true
}
```

## Verification

```powershell
ruff check .
ruff format --check .
pytest -v
```
