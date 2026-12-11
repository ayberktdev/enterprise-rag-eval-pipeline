# enterprise-rag-eval-pipeline

A production-oriented Retrieval-Augmented Generation (RAG) system for technical PDF and Markdown documentation, built with FastAPI, Qdrant Hybrid Search (Dense + Sparse BM25 RRF), Two-Stage Reranking, Pydantic v2 Strict Grounding, Input Guardrails, TTL/LRU Query Caching, Langfuse v3 Observability, an MCP Server, and a CI-gated Evaluation & Ablation Harness.

## Demo
https://github.com/user-attachments/assets/b83a79e1-05d0-4296-9bba-c2647367689c



## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion"]
        Docs["PDF / Markdown Docs"] --> Loader["Document Loader"]
        Loader --> Chunker["RecursiveChunker (uuid5)"]
        Chunker --> DenseEmb["EmbeddingProvider (Dense)"]
        Chunker --> SparseEnc["BM25HashSparseEncoder (Sparse)"]
        DenseEmb --> Indexer["QdrantIndexer"]
        SparseEnc --> Indexer
        Indexer --> Qdrant[("Qdrant (Named Vectors + IDF)")]
        Indexer -.->|"Invalidate on /ingest"| Cache
    end

    subgraph Online["Online Query (FastAPI / MCP)"]
        User["Client / AI Agent"] --> API["FastAPI (/query) or MCP (search_knowledge_base)"]
        API --> Guard["PromptInjectionGuard"]
        Guard -->|"Blocked"| BlockResp["AnswerResponse (grounded=false)"]
        Guard -->|"Allowed"| Cache["QueryCache (TTL + LRU)"]
        Cache -->|"Hit"| CachedResp["AnswerResponse (cache_hit=true)"]
        Cache -->|"Miss"| Retriever["QdrantRetriever (Prefetch + Fusion.RRF)"]
        Qdrant --> Retriever
        Retriever --> Reranker["RerankerProvider (top_k -> top_n)"]
        Reranker --> Generator["GroundedGenerator (Pydantic v2 + Citation Check)"]
        Generator --> Resp["AnswerResponse"]
        Generator --> Cache
    end

    subgraph Ops["Observability & CI Eval Gate"]
        API --> Tracer["CompositeTraceRecorder (InMemory + Langfuse v3)"]
        Golden["35-Case Golden Dataset"] --> Eval["RAGEvaluator & Ablation Benchmark"]
        Eval --> CI["GitHub Actions (ruff + pytest + src.eval.runner)"]
    end
```

## Ablation Benchmark (35-Case Golden Dataset)

Measured with `python -m src.eval.benchmark --output-dir artifacts/benchmark` on the 3-document corpus (`sample_architecture.md`, `incident_error_codes.md`, `security_auth_policy.md`) using `MockEmbeddingProvider`, `MockLLMProvider`, and `HeuristicJudge`:

| Configuration | Hit-Rate | Ctx Precision | Grounding Acc | Faithfulness | Avg Latency (ms) | Cache Hit | LLM Calls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dense_only` | 96.43% | 0.800 | 91.43% | 0.761 | 0.507 | 0.00% | 29 |
| `hybrid_no_rerank` | 100.00% | 0.652 | 85.71% | 0.702 | 1.242 | 0.00% | 33 |
| `hybrid_plus_rerank` | 100.00% | 0.633 | 85.71% | 0.712 | 1.390 | 0.00% | 33 |
| `hybrid_rerank_warm_cache` | 100.00% | 0.857 | 85.71% | 0.737 | 0.013 | 100.00% | 0 |

Key takeaways:
- Adding BM25 sparse retrieval + RRF raised retrieval hit-rate from `96.43%` (`dense_only`) to `100.00%`.
- Adding `LexicalCrossReranker` improved faithfulness (`0.702` -> `0.712`) over un-reranked hybrid retrieval.
- Warm `QueryCache` cut average latency from `1.390 ms` down to `0.013 ms` and eliminated all `33` LLM calls (`100.00%` cache hit).

## Project Layout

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
│   │   ├── cache.py                # TTL + LRU QueryCache with ingestion invalidation
│   │   ├── guardrails.py           # PromptInjectionGuard input safety filter
│   │   ├── generator.py            # GroundedGenerator + Gemini/OpenAI/Mock LLM adapters
│   │   └── schemas.py              # Pydantic v2 request/response & grounding validator
│   ├── observability/
│   │   └── tracer.py               # StepTimer, QueryTrace, CompositeTraceRecorder, Langfuse v3
│   ├── eval/
│   │   ├── evaluator.py            # RAGEvaluator, HeuristicJudge, LLMJudge, JSON/MD reports
│   │   ├── runner.py               # CLI regression eval gate for CI
│   │   └── benchmark.py            # 4-configuration ablation benchmark runner
│   ├── api/
│   │   └── main.py                 # FastAPI endpoints (/health, /ingest, /query, /traces)
│   └── mcp/
│       └── server.py               # FastMCP server exposing search_knowledge_base
├── tests/                          # Unit, hybrid/rerank, cache, benchmark, MCP, eval, API tests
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

Use `LLM_PROVIDER=mock` and `EMBEDDING_PROVIDER=mock` for offline testing, or set `gemini` / `openai` with the corresponding API key. Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to stream traces to Langfuse.

### 3. Run the FastAPI Service

```powershell
uvicorn src.api.main:app --reload
```

Swagger UI is available at `http://localhost:8000/docs`.

### 4. Ingest, Query, and Inspect Traces

```powershell
# Ingest documents from data/ (automatically invalidates QueryCache)
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ingest `
  -ContentType "application/json" `
  -Body '{"path": "data"}'

# Ask a grounded question (1st call: cache_hit=false, 2nd call: cache_hit=true)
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

## Verification & Benchmarks

```powershell
ruff check .
ruff format --check .
pytest -v
python -m src.eval.runner --output-dir artifacts/eval
python -m src.eval.benchmark --output-dir artifacts/benchmark
```
