from collections.abc import Iterable
from contextvars import ContextVar, Token
from types import TracebackType
from uuid import UUID

from pydantic import BaseModel, Field

from rag.retriever.schema import RetrievedChunk


class ToolRequestScope(BaseModel):
    """Per-request security and deduplication scope shared with MCP tool services."""

    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to isolate turn memory lookups.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional document ID allowlist enforced during retrieval expansion.",
    )
    allowed_asset_keys: set[str] = Field(
        default_factory=set,
        description="S3 asset keys present in active chunks that vision inspection may access.",
    )
    seen_chunk_ids: set[UUID] = Field(
        default_factory=set,
        description="Chunk IDs already shown to the model so re-retrieval avoids duplicates.",
    )

    def register_chunks(self, chunks: Iterable[RetrievedChunk]) -> None:
        """Record newly surfaced chunks and any S3 image asset keys they reference."""
        for chunk in chunks:
            self.seen_chunk_ids.add(chunk.chunk_id)
            if (
                chunk.asset_metadata is not None
                and chunk.asset_metadata.asset_key
                and chunk.asset_metadata.asset_key.startswith("s3://")
            ):
                self.allowed_asset_keys.add(chunk.asset_metadata.asset_key)


_request_scope_var: ContextVar[ToolRequestScope | None] = ContextVar(
    "mcp_tool_request_scope",
    default=None,
)


def get_request_scope() -> ToolRequestScope | None:
    """Return the active ToolRequestScope, or None when invoked outside a router call."""
    return _request_scope_var.get()


class tool_request_scope:
    """Sync and async context manager binding a ToolRequestScope for one route execution."""

    def __init__(self, scope: ToolRequestScope) -> None:
        self._scope = scope
        self._token: Token[ToolRequestScope | None] | None = None

    def __enter__(self) -> ToolRequestScope:
        self._token = _request_scope_var.set(self._scope)
        return self._scope

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._token is not None:
            _request_scope_var.reset(self._token)
            self._token = None

    async def __aenter__(self) -> ToolRequestScope:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)
