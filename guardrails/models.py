from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional


class GuardStatus(str, Enum):
    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"


class InputGuardResult(BaseModel):
    status: GuardStatus
    topic_score: float = Field(ge=0.0, le=1.0)
    safety_score: float = Field(ge=0.0, le=1.0)
    reason: str


class HallucinationResult(BaseModel):
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    is_grounded: bool
    low_confidence_claims: list[str]


class TopicDriftResult(BaseModel):
    similarity_score: float = Field(ge=0.0, le=1.0)
    on_topic: bool


class FormatResult(BaseModel):
    length_ok: bool
    char_count: int
    issues: list[str]


class GuardedResponse(BaseModel):
    answer: str
    final_status: GuardStatus
    flags: list[str]
    input_guard: InputGuardResult
    hallucination: Optional[HallucinationResult] = None
    topic_drift: Optional[TopicDriftResult] = None
    format_check: Optional[FormatResult] = None
