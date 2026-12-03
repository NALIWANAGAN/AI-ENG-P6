import hashlib
import logging
from pathlib import Path

from pydantic import BaseModel
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from clients.qdrant_client import qdrant_client
from core.settings import settings

logger = logging.getLogger(__name__)


class DedupResult(BaseModel):
    """Result of the Stage 1 exact-match duplicate check."""

    is_duplicate: bool
    content_hash: str
    existing_document_id: str | None = None


class Deduplication:
    """Stage 1 exact-match gate: skips re-ingesting files already stored in Qdrant."""

    def __init__(
        self,
        collection_name: str = f"{settings.APP_NAME}_prototype",
    ):
        self.collection_name = collection_name

    def compute_file_hash(self, path: Path | str) -> str:
        """Compute the SHA-256 hex digest of a local file's raw bytes."""
        file_path = Path(path)
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            chunk = f.read(65536)
            while chunk:
                hasher.update(chunk)
                chunk = f.read(65536)
        return hasher.hexdigest()

    async def check_content_matching(
        self,
        path: Path | str | None = None,
        content_hash: str | None = None,
    ) -> DedupResult:
        """Check Qdrant for an existing document with the same SHA-256 content_hash.

        Pass either ``content_hash`` (e.g. from ``LoadedFile.content_hash``) or ``path``.
        """
        if content_hash is None:
            if path is None:
                raise ValueError("Provide either 'path' or 'content_hash'.")
            content_hash = self.compute_file_hash(path)

        client = qdrant_client()
        if not await client.collection_exists(self.collection_name):
            return DedupResult(is_duplicate=False, content_hash=content_hash)

        records, _ = await client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="content_hash",
                        match=MatchValue(value=content_hash),
                    )
                ]
            ),
            limit=1,
            with_payload=["document_id", "content_hash"],
            with_vectors=False,
        )

        if not records:
            return DedupResult(is_duplicate=False, content_hash=content_hash)

        payload = records[0].payload or {}
        existing_doc_id = payload.get("document_id")
        logger.info(
            "Exact duplicate found (content_hash=%s, document_id=%s). Skipping ingestion.",
            content_hash,
            existing_doc_id,
        )
        return DedupResult(
            is_duplicate=True,
            content_hash=content_hash,
            existing_document_id=str(existing_doc_id) if existing_doc_id else None,
        )
