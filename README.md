# enterprise-rag-eval-pipeline

A Qdrant-backed Retrieval-Augmented Generation (RAG) service for technical PDF and Markdown documentation, built with FastAPI, Pydantic v2 structured outputs, Hybrid Search, Reranking, MCP server, input guardrails, Langfuse observability, and a CI-gated evaluation harness.

## Current Status

**Phase 1 (Complete):**
- Document ingestion pipeline for `.md` and `.pdf` files with page-level metadata
- Recursive text chunking with deterministic `uuid5` IDs for idempotent Qdrant upserts
- Provider-agnostic `EmbeddingProvider` and `LLMProvider` interfaces (`gemini`, `openai`, `mock`)
- Strict grounding contract (`AnswerResponse`: `answer`, `citations`, `grounded`) with pre-generation short-circuiting and post-generation `chunk_id` verification
- FastAPI service (`GET /health`, `POST /ingest`, `POST /query`) with dependency injection
- Automated `ruff` lint/format checks and `pytest` suite via GitHub Actions

**Phase 2 (Complete):**
- Hybrid Search combining named `dense` vectors with `BM25HashSparseEncoder` (`sparse` vectors + Qdrant `Modifier.IDF`) using `Prefetch` and `Fusion.RRF`
- Two-stage retrieval with `RerankerProvider` (`LexicalCrossReranker` / `NoOpReranker`) slicing `top_k` candidates down to `rerank_top_n`
- Model Context Protocol (MCP) server exposing `search_knowledge_base` with per-attempt timeout and retry backoff

**Phase 3 (Complete):**
- Deterministic input guardrail (`PromptInjectionGuard`) blocking prompt injection and jailbreak patterns before retrieval
- Step-level observability (`StepTimer`, `QueryTrace`, `CompositeTraceRecorder`, `LangfuseTraceExporter` v3 spans/generations, `GET /traces`)
- CI-gated regression evaluation harness (`RAGEvaluator`, `python -m src.eval.runner`) over a 35-case multi-document golden dataset (`data/eval/golden_dataset.json`) measuring retrieval hit-rate, context precision, grounding accuracy, faithfulness, and answer relevance

## Architecture

```text
Offline Ingestion:
  data/*.md, *.pdf -> loader -> RecursiveChunker (uuid5)
    -> EmbeddingProvider (dense) + BM25HashSparseEncoder (sparse)
    -> QdrantIndexer -> Qdrant

Online Query (FastAPI / MCP):
  Question -> PromptInjectionGuard -> QdrantRetriever (Prefetch dense + sparse -> Fusion.RRF)
    -> RerankerProvider (top_k -> top_n)
    -> GroundedGenerator -> AnswerResponse (+ QueryTrace -> InMemory + Langfuse)
```

### Project Layout

```text
├── .github/workflows/ci.yml        # Ruff lint/format + Pytest + Regression Eval Gate
├── data/
│   ├── sample_architecture.md      # API rate-limiting architecture doc
│   ├── incident_error_codes.md     # Gateway error runbook (ERR-4092, ERR-5001, etc.)
│   ├── security_auth_policy.md     # OAuth2/JWT, mTLS, RBAC & audit policy
│   └── eval/golden_dataset.json    # 35-case positive + out-of-scope eval dataset
├── src/
│   ├── config.py                   # pydantic-settings configuration with SecretStr
│   ├── ingestion/
│   │   ├── loader.py               # Markdown & page-aware PDF loader
│   │   ├── chunker.py              # Recursive splitter with overlap & deterministic IDs
│   │   └── indexer.py              # Batched Qdrant named dense + sparse upsert
│   ├── rag/
│   │   ├── embeddings.py           # Gemini, OpenAI, and deterministic mock embeddings
│   │   ├── sparse.py               # Deterministic BM25-TF sparse encoder with stopword filtering
│   │   ├── retriever.py            # Hybrid Qdrant retriever (Prefetch + Fusion.RRF)
│   │   ├── reranker.py             # RerankerProvider protocol & LexicalCrossReranker
│   │   ├── guardrails.py           # PromptInjectionGuard input safety filter
│   │   ├── generator.py            # GroundedGenerator + Gemini/OpenAI/Mock LLM adapters
│   │   └── schemas.py              # Pydantic v2 request/response & grounding validator
│   ├── observability/
│   │   └── tracer.py               # StepTimer, QueryTrace, CompositeTraceRecorder, LangfuseTraceExporter
│   ├── eval/
│   │   ├── evaluator.py            # RAGEvaluator, HeuristicJudge, LLMJudge, JSON/MD reports
│   │   └── runner.py               # CLI regression eval gate for CI
│   ├── api/
│   │   └── main.py                 # FastAPI endpoints (/health, /ingest, /query, /traces)
│   └── mcp/
│       └── server.py               # FastMCP server exposing search_knowledge_base
├── tests/                          # Unit, hybrid/rerank, MCP, eval, guardrails, API tests
├── docker-compose.yml              # Local Qdrant service (v1.13.4)
├── pyproject.toml                  # Ruff & Pytest configuration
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

Use `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock` for offline testing, or set `gemini` / `openai` with the corresponding API key. To enable live Langfuse tracing, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.

### 3. Run the FastAPI Service

```powershell
uvicorn src.api.main:app --reload
```

Swagger UI is available at `http://localhost:8000/docs`.

### 4. Ingest, Query, and Inspect Traces

```powershell
# Ingest documents from data/
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ingest `
  -ContentType "application/json" `
  -Body '{"path": "data"}'

# Ask a grounded question
$body = @{ question = "What triggers error ERR-4092?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/query `
  -ContentType "application/json" `
  -Body $body | ConvertTo-Json -Depth 5

# Inspect recent step-level latency and token traces
Invoke-RestMethod -Uri http://localhost:8000/traces | ConvertTo-Json -Depth 5
```

### 5. Run the MCP Server

```powershell
python -m src.mcp.server
```

Exposes the `search_knowledge_base(question, top_k=10, source_filter=None)` tool over stdio for MCP-compatible agents.

## Verification & Regression Eval

```powershell
ruff check .
ruff format --check .
pytest -v
python -m src.eval.runner --output-dir artifacts/eval
```
