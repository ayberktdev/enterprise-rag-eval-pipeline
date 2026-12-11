import time
from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from src.api.main import app, get_qdrant_client, get_query_cache, get_trace_recorder
from src.config import Settings, get_settings
from src.observability.tracer import CompositeTraceRecorder
from src.rag.cache import QueryCache
from src.rag.schemas import AnswerResponse, Citation


def test_query_cache_normalization_ttl_and_lru_eviction() -> None:
    cache = QueryCache(ttl_seconds=0.1, max_size=2)
    ans = AnswerResponse(
        answer="Token bucket is used.",
        citations=[Citation(chunk_id="c1", source="arch.md", quote="token bucket")],
        grounded=True,
    )

    cache.set("What is the rate limit?", ans, source_filter="arch.md")
    hit = cache.get("  what   is THE rate LIMIT? ", source_filter="arch.md")
    assert hit is not None
    assert hit.cache_hit is True
    assert cache.get("What is the rate limit?", source_filter="other.md") is None

    # LRU eviction when max_size=2
    cache.set("Question 2", ans)
    cache.set("Question 3", ans)
    assert len(cache) == 2
    assert cache.get("What is the rate limit?", source_filter="arch.md") is None

    # TTL expiration
    time.sleep(0.12)
    assert cache.get("Question 2") is None


def test_api_cache_hit_and_ingest_invalidation(tmp_path: Path) -> None:
    doc = tmp_path / "policy.md"
    doc.write_text("API tokens expire after 15 minutes and use RS256.", encoding="utf-8")

    memory_client = QdrantClient(":memory:")
    recorder = CompositeTraceRecorder()
    cache = QueryCache(ttl_seconds=300, max_size=100)
    settings = Settings(
        qdrant_collection="cache_api_test",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dim=256,
        min_score=0.15,
    )

    app.dependency_overrides[get_qdrant_client] = lambda: memory_client
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_trace_recorder] = lambda: recorder
    app.dependency_overrides[get_query_cache] = lambda: cache

    client = TestClient(app)
    try:
        assert client.post("/ingest", json={"path": str(tmp_path)}).status_code == 200

        # 1st query -> cache miss
        res_1 = client.post("/query", json={"question": "When do API tokens expire?"})
        assert res_1.status_code == 200
        assert res_1.json()["cache_hit"] is False
        assert res_1.json()["grounded"] is True

        # 2nd normalized query -> cache hit
        res_2 = client.post("/query", json={"question": "  when do   api tokens expire? "})
        assert res_2.status_code == 200
        assert res_2.json()["cache_hit"] is True

        traces = client.get("/traces").json()
        assert traces[-1]["cache_hit"] is True
        assert traces[-1]["prompt_tokens_est"] == 0

        # Re-ingest must invalidate cache
        assert client.post("/ingest", json={"path": str(tmp_path)}).status_code == 200
        res_3 = client.post("/query", json={"question": "When do API tokens expire?"})
        assert res_3.status_code == 200
        assert res_3.json()["cache_hit"] is False
    finally:
        app.dependency_overrides.clear()
