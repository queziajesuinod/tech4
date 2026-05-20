"""Modelos Pydantic que implementam o contrato de dados entre módulos."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class Modality(str, Enum):
    VIDEO = "video"
    AUDIO = "audio"
    TEXT = "text"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


def _risk_from_score(score: float) -> RiskLevel:
    if score < 0.25:
        return RiskLevel.LOW
    if score < 0.55:
        return RiskLevel.MEDIUM
    if score < 0.80:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


class Evidence(BaseModel):
    type: str
    confidence: float = Field(ge=0.0, le=1.0)
    description: str
    frame: Optional[int] = None
    timestamp_ms: Optional[float] = None
    bbox: Optional[list[float]] = Field(default=None, min_length=4, max_length=4)


class ModalityMetadata(BaseModel):
    duration_ms: Optional[float] = None
    file_name: Optional[str] = None
    model_version: Optional[str] = None
    processing_time_ms: Optional[float] = None


class ModalityScore(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    modality: Modality
    score: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    evidences: list[Evidence] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: ModalityMetadata = Field(default_factory=ModalityMetadata)

    @classmethod
    def build(
        cls,
        modality: Modality,
        score: float,
        evidences: list[Evidence],
        session_id: str | None = None,
        **metadata_kwargs,
    ) -> "ModalityScore":
        return cls(
            session_id=session_id or str(uuid4()),
            modality=modality,
            score=round(score, 4),
            risk_level=_risk_from_score(score),
            evidences=evidences,
            metadata=ModalityMetadata(**metadata_kwargs),
        )


class FusionResult(BaseModel):
    session_id: str
    fused_score: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    modality_scores: list[ModalityScore]
    is_anomaly: bool = False
    alert_triggered: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
