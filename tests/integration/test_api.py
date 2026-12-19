import pytest
from fastapi.testclient import TestClient

from clauseguard.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_query_endpoint(client):
    r = client.post("/query", json={"query": "Section 87A rebate maximum FY 2025-26",
                                     "effective_fy": "2025-26", "status": "active",
                                     "use_cache": False})
    assert r.status_code == 200
    body = r.json()
    assert "answer" in body and "chunks" in body


def test_query_stream_endpoint(client):
    r = client.post("/query/stream", json={"query": "standard deduction salary new regime",
                                            "effective_fy": "2025-26", "status": "active"})
    assert r.status_code == 200
    assert "event: meta" in r.text


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "latency_ms" in r.json()
