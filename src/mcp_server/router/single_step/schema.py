from uuid import UUID

from pydantic import BaseModel, Field


# ===========================================================================================
# GUARDRAIL MODELS
# ===========================================================================================


class ValidatedTurnLookup(BaseModel):
    """Sanitized and thread-isolated turn lookup arguments."""

    thread_id: str = Field(description="Enforced active conversation thread ID.")
    turn_ids: list[str] = Field(description="Deduplicated, validated turn IDs to fetch.")


class ValidatedSearchParams(BaseModel):
    """Sanitized parameters for semantic chunk re-retrieval."""

    query: str = Field(description="Cleaned semantic search query.")
    chunk_types: list[str] | None = Field(
        default=None,
        description="Optional validated chunk type filter.",
    )
    top_k: int = Field(description="Capped number of chunks to return.")
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional enforced document ID filter from request scope.",
    )
    exclude_chunk_ids: set[UUID] = Field(
        default_factory=set,
        description="Previously seen chunk IDs to deduplicate.",
    )


class ValidatedExpandParams(BaseModel):
    """Sanitized parameters for structural chunk neighbor expansion."""

    chunk_id: UUID = Field(description="Target chunk ID to expand around.")
    include_prev: bool = Field(default=True, description="Whether to fetch prev_id neighbor.")
    include_next: bool = Field(default=True, description="Whether to fetch next_id neighbor.")
    include_parent: bool = Field(default=False, description="Whether to fetch parent_id chunk.")
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional enforced document ID filter from request scope.",
    )


class ValidatedVisionParams(BaseModel):
    """Sanitized and scope-verified inputs for image inspection."""

    asset_key: str = Field(description="Validated S3 asset URI (s3://bucket/object_key).")
    object_key: str = Field(description="Extracted S3 object key within the bucket.")
    question: str = Field(description="Cleaned visual inspection prompt.")
