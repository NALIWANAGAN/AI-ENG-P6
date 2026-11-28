from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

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
        chunker: Any | None = None,
        path: Path | str | None = None,
        source: str | None = None,
    ) -> list[DocumentChunk]:
        """Chunk the document into ``list[DocumentChunk]``."""

    @abstractmethod
    def chunker(
        self,
        tokenizer: Any | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
    ) -> Any:
        """Build the underlying tokenizer-aware node parser / chunker."""
