import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from llama_index.core.schema import BaseNode

from chunckings.schema import DocumentChunk


class BaseChunker(ABC):
    """Base contract for document chunkers returning ``list[DocumentChunk]``."""

    def __init__(
        self,
        path: Path | str | None = None,
        source: str | None = None,
    ):
        self.path: Path | str | None = (
            path
            if path is None or (isinstance(path, str) and path.startswith(("http://", "https://")))
            else Path(path)
        )
        self.source: str | None = source if source is not None else (
            str(self.path) if self.path is not None else None
        )

    @abstractmethod
    def chunk(
        self,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> list[DocumentChunk]:
        """Chunk the document into ``list[DocumentChunk]``."""

    def to_uuid(self, raw_id: str | None) -> UUID | None:
        if raw_id is None:
            return None
        try:
            return UUID(raw_id)
        except ValueError:
            return uuid5(NAMESPACE_URL, raw_id)

    def extract_content_hash(
        self,
        node: BaseNode,
        metadata: dict[str, Any],
        content: str,
        content_hash: str | None = None,
    ) -> str:
        """Return file-level content_hash if provided, otherwise fall back to doc/content hash."""
        if content_hash is not None:
            return content_hash
        origin = metadata.get("origin")
        if isinstance(origin, dict) and origin.get("binary_hash") is not None:
            return str(origin["binary_hash"])
        if node.source_node is not None and node.source_node.hash:
            return node.source_node.hash
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

