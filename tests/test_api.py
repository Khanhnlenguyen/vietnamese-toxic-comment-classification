from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture(scope="module")
def client(shipped_model):
    from api.main import app
    from fastapi.testclient import TestClient

    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict(client):
    body = client.post("/predict", json={"text": "đồ ngu vcl"}).json()
    assert body["label"] == "offensive"
    assert "*" in body["masked"]
    assert set(body["probabilities"]) == {"clean", "offensive", "hate_speech", "spam"}


def test_batch_and_limits(client):
    assert len(client.post("/predict/batch", json={"texts": ["a", "b"]}).json()) == 2
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict", json={"text": "a" * 5001}).status_code == 422


def test_serves_web(client):
    assert "Chấm bình luận" in client.get("/").text
