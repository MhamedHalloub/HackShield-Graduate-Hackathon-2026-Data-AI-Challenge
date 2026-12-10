"""Typed contracts shared by every stage of the pipeline.

The EvidenceStore models mirror ``contracts/evidence-store.schema.json``.
Agents write ``Evidence``; downstream stages (auditor, fraud, arbiter) only
read the EvidenceStore. Anything that is not in the store does not exist for
the arbiter.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EVIDENCE_ID_PATTERN = r"^ev-[a-z0-9-]+$"


class ErrorState(str, Enum):
    """The five error states required by ARCHITECTURE.md."""

    INVALID_INPUT = "invalid_input"
    LOW_QUALITY = "low_quality"
    EXTRACTION_FAILED = "extraction_failed"
    CITATION_INVALID = "citation_invalid"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


SourceType = Literal["form", "image", "pdf", "audio", "contract"]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(pattern=EVIDENCE_ID_PATTERN)
    source_type: SourceType
    source_ref: str | None = None
    claim: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    attributes: dict[str, Any] = Field(default_factory=dict)
    produced_by: str | None = None  # agent name, for traceability


class FraudSignal(BaseModel):
    code: str
    weight: float = Field(ge=0, le=1)
    description: str
    evidence_ids: list[str] = Field(default_factory=list)


class Fraud(BaseModel):
    score: float = Field(ge=0, le=1)
    signals: list[str]
    details: list[FraudSignal] = Field(default_factory=list)


class Consistency(BaseModel):
    status: Literal["consistent", "ambiguous", "inconsistent"]
    issues: list[str]
    details: list[dict[str, Any]] = Field(default_factory=list)


class AgentIssue(BaseModel):
    """Failure or degradation reported by a specialist, kept observable."""

    agent: str
    state: ErrorState
    message: str
    source_ref: str | None = None


class EvidenceStore(BaseModel):
    claim_id: str
    domain: Literal["auto"] = "auto"
    evidences: list[Evidence]
    fraud: Fraud = Field(default_factory=lambda: Fraud(score=0.0, signals=[]))
    consistency: Consistency = Field(
        default_factory=lambda: Consistency(status="consistent", issues=[])
    )
    issues: list[AgentIssue] = Field(default_factory=list)

    @field_validator("evidences")
    @classmethod
    def _unique_ids(cls, v: list[Evidence]) -> list[Evidence]:
        ids = [e.evidence_id for e in v]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate evidence ids: {sorted(dup)}")
        return v

    # ---- read helpers (used by auditor / fraud / arbiter) -----------------
    def get(self, evidence_id: str) -> Evidence | None:
        return next((e for e in self.evidences if e.evidence_id == evidence_id), None)

    def ids(self) -> set[str]:
        return {e.evidence_id for e in self.evidences}

    def by_kind(self, kind: str) -> list[Evidence]:
        return [e for e in self.evidences if e.attributes.get("kind") == kind]

    def first(self, kind: str) -> Evidence | None:
        found = self.by_kind(kind)
        return found[0] if found else None


Decision = Literal["covered", "not_covered", "undetermined"]
Route = Literal["automatic", "human_review", "fraud_review"]


class ReasoningStep(BaseModel):
    statement: str
    citations: list[str]


class DecisionRecord(BaseModel):
    claim_id: str
    decision: Decision
    route: Route
    fraud_score: float
    fraud_risk: Literal["low", "medium", "high", "unknown"]
    fraud_signals: list[str]
    eligible_amount_eur: float | None
    citations: list[str]
    confidence: float = Field(ge=0, le=1)
    needs_human_review: bool
    explanation: str
    reasoning: list[ReasoningStep]
    error_states: list[ErrorState] = Field(default_factory=list)
    arbiter: str = "rules"
