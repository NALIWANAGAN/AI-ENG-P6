from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator
from core.settings import settings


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

# ===========================================================================================
# ROUTER PIPELINE MODELS
# ===========================================================================================



# ===========================================================================================
# SNAPSHOT MODELS
# ===========================================================================================
class SnapshotRequest(BaseModel):
    """For fast super short conversation only such as greetings, rephrasing, basic questions and tasks, obvious, and simple math."""
    query: str | None = Field(default=None, description="User message.")
    conversation_summary: str | None = Field(default=None, description="Optional conversation summary of the thread.")
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="Up to 2 previous summarised turns (oldest first).",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str | None) -> str | None:
        if q is None:
            return None
        cleaned = q.strip()
        return cleaned if cleaned else None


class SnapshotResponse(BaseModel):
    """Holding supershort, fast model response."""
    route: PipelineRoute = Field(
        default=PipelineRoute.SNAPSHOT,
        description="Pipeline route that produced this response.",
    )
    model_answer: str | None = Field(default=None, description="Concise direct reply.")
    model_name: str | None = Field(default=settings.MAIN_LLM_MODEL_NAME, description="Model used.")
    latency_ms: float = Field(description="Execution time in ms.")










