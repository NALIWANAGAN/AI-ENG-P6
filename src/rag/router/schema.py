from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class PipelineRoute(str, Enum):
    SNAPSHOT = "snapshot"
    SINGLE_STEP = "single_step"
    MULTI_STEP = "multi_step"
    AGENTIC = "agentic"


class RoutingDecision(BaseModel):
    route: PipelineRoute = Field(
        default=PipelineRoute.SINGLE_STEP,
        description="Target RAG pipeline route selected for the user query.",
    )
    confidence: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Confidence score (from 0.0 to 1.0) of the model when deciding the route.",
    )
    reason: str | None = Field(
        default=None,
        description="1-sentence rationale explaining why this route was selected.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when an agentic or ambiguous query likely needs a follow-up question to the user.",
    )
    fallback_used: bool = Field(
        default=False,
        description="True when a safety escalation or error fallback overrode the raw model output.",
    )

    @field_validator("route", mode="before")
    @classmethod
    def normalize_route(cls, value: Any) -> Any:
        """Accept case/separator variations from small LLMs (e.g. 'SINGLE-STEP', 'SNAPSHOT')."""
        if isinstance(value, str):
            return value.strip().lower().replace("-", "_").replace(" ", "_")
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, value: Any) -> Any:
        """Clamp numeric confidence values into [0.0, 1.0] before range validation."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return max(0.0, min(1.0, float(value)))
        if isinstance(value, str):
            try:
                return max(0.0, min(1.0, float(value.strip())))
            except ValueError:
                return value
        return value
