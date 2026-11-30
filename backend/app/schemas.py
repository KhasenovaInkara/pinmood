from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["质量非常好，物流也很快！"])
    translate: bool = True
    compare: bool = Field(False, description="дополнительно вернуть ответ бейзлайна для сравнения")
    model: Optional[Literal["bert", "baseline"]] = Field(None, description="по умолчанию — основная модель")


class Translation(BaseModel):
    text: Optional[str] = None
    ok: bool = False
    source: Optional[str] = None
    error: Optional[str] = None


class ModelAnswer(BaseModel):
    model: str
    label: str
    label_ru: str
    sentiment: str
    confidence: float
    probabilities: dict[str, float]
    is_uncertain: bool


class PredictResponse(ModelAnswer):
    text: str
    clean_text: str
    translation: Optional[Translation] = None
    compare: Optional[ModelAnswer] = None
    latency_ms: float
