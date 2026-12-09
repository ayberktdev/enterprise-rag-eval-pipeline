from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from src.api.main import app, get_qdrant_client
from src.config import Settings, get_settings


def _build_test_client() -> TestClient:
    memory_client = QdrantClient(":memory:")
    test_settings = Settings(
        environment="local",
        qdrant_collection="test_collection",
        llm_provider="mock",
        embedding_provider="mock",
        embedding_dim=256,
        min_score=0.2,
    )

    app.dependency_overrides[get_qdrant_client] = lambda: memory_client
    app.dependency_overrides[get_settings] = lambda: test_settings
    return TestClient(app)


def test_health_endpoint() -> None:
    client = _build_test_client()
    try:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["qdrant_connected"] is True
        assert body["llm_provider"] == "mock"
    finally:
        app.dependency_overrides.clear()


def test_ingest_and_query_end_to_end(tmp_path: Path) -> None:
    doc = tmp_path / "security.md"
    doc.write_text(
        "All API tokens expire after 24 hours and must be rotated via the identity service.",
        encoding="utf-8",
    )

    client = _build_test_client()
    try:
        ingest_res = client.post("/ingest", json={"path": str(tmp_path)})
        assert ingest_res.status_code == 200
        assert ingest_res.json()["documents_loaded"] == 1
        assert ingest_res.json()["chunks_indexed"] >= 1

        grounded_res = client.post(
            "/query",
            json={"question": "When do API tokens expire and how are they rotated?"},
        )
        assert grounded_res.status_code == 200
        grounded_body = grounded_res.json()
        assert grounded_body["grounded"] is True
        assert len(grounded_body["citations"]) == 1
        assert grounded_body["citations"][0]["source"] == "security.md"

        ungrounded_res = client.post(
            "/query",
            json={"question": "What is the recipe for chocolate lava cake?"},
        )
        assert ungrounded_res.status_code == 200
        ungrounded_body = ungrounded_res.json()
        assert ungrounded_body["grounded"] is False
        assert ungrounded_body["citations"] == []
    finally:
        app.dependency_overrides.clear()


def test_ingest_missing_path_returns_404() -> None:
    client = _build_test_client()
    try:
        response = client.post("/ingest", json={"path": "nonexistent_dir_xyz"})
        assert response.status_code == 404
    finally:
        app.dependency_overrides.clear()
