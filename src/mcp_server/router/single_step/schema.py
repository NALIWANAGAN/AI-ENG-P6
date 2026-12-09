from typing import Any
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


class SQLValidationResult(BaseModel):
    """Structured result from SQLGlot AST validation of a read-only SQL query."""

    allowed: bool = Field(
        default=False,
        description="True when the SQL query passed all read-only AST and safety checks.",
    )
    notice: str = Field(
        description="Human- and LLM-readable message explaining approval or rejection.",
    )
    normalized_sql: str | None = Field(
        default=None,
        description="Normalized, row-capped SQL emitted from the AST when allowed.",
    )


# ===========================================================================================
# DUCKDB SQL TOOL MODELS
# ===========================================================================================


class DuckDBQueryResponse(BaseModel):
    """Structured result of a read-only DuckDB SQL query."""

    columns: list[str] = Field(
        default_factory=list,
        description="Ordered column names returned by the query.",
    )
    rows: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Query result rows mapped as column name to JSON-safe value.",
    )
    row_count: int = Field(
        default=0,
        ge=0,
        description="Total number of rows returned.",
    )
    truncated: bool = Field(
        default=False,
        description="True when the result set hit the configured maximum row cap.",
    )
    executed_sql: str = Field(
        description="Validated read-only SQL statement executed against DuckDB.",
    )
