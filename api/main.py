"""REST API: ``uvicorn api.main:app``. Tài liệu tương tác ở ``/docs``."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from vitoxic import __version__
from vitoxic.config import ROOT
from vitoxic.inference import Prediction, ToxicClassifier

Comment = Annotated[str, StringConstraints(max_length=5000)]


class TextIn(BaseModel):
    text: Comment = Field(examples=["App ngu vl, bug hoài không fix"])


class BatchIn(BaseModel):
    texts: list[Comment] = Field(min_length=1, max_length=500)


class TokenOut(BaseModel):
    text: str
    start: int
    end: int
    toxicity: float
    flagged: bool = Field(description="Token này có bị che không")


class ResultOut(BaseModel):
    label: str
    toxicity: float = Field(description="Tổng xác suất offensive và hate_speech")
    probabilities: dict[str, float]
    masked: str = Field(description="Văn bản đã che cụm từ độc hại")
    tokens: list[TokenOut]


app = FastAPI(
    title="ViToxic API",
    version=__version__,
    description="Phân loại bình luận tiếng Việt (clean, offensive, hate_speech, spam) "
    "và chỉ ra cụm từ độc hại.",
)


@lru_cache(maxsize=1)
def classifier() -> ToxicClassifier:
    return ToxicClassifier.load()


def render(r: Prediction) -> dict:
    d = r.to_dict()
    d.pop("text")
    return d


@app.get("/health")
def health() -> dict:
    classifier()
    return {"status": "ok", "version": __version__}


@app.post("/predict", response_model=ResultOut)
def predict(body: TextIn) -> dict:
    return render(classifier().predict(body.text))


@app.post("/predict/batch", response_model=list[ResultOut])
def predict_batch(body: BatchIn) -> list[dict]:
    return [render(r) for r in classifier().predict_many(body.texts)]


# Phục vụ luôn trang web, nên một container là đủ cho cả giao diện lẫn API.
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
