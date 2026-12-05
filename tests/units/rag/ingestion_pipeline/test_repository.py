from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import IntegrityError

from rag.ingestion_pipeline.model import Document
from rag.ingestion_pipeline.repository import IngestionRepository


def _sample_doc_dict(**overrides) -> dict:
    data = {
        "source": "s3://project-storage/rag/document/20261205T120000_abcd1234/report.pdf",
        "filename": "report.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 4096,
        "storage_key": "rag/document/20261205T120000_abcd1234/report.pdf",
    }
    data.update(overrides)
    return data


@pytest.fixture
def mock_db() -> MagicMock:
    session = MagicMock()
    session.add_all = MagicMock()
    session.flush = AsyncMock(return_value=None)
    session.commit = AsyncMock(return_value=None)
    session.rollback = AsyncMock(return_value=None)
    return session


@pytest.fixture
def repo(mock_db: MagicMock) -> IngestionRepository:
    return IngestionRepository(db=mock_db)


# =======================================================
# IngestionRepository.create_documents
# =======================================================


@pytest.mark.anyio
class TestCreateDocuments:
    async def test_happy_adds_documents_and_flushes_without_committing(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        payload = [
            _sample_doc_dict(
                filename="a.pdf",
                storage_key="rag/document/20261205T120000_11111111/a.pdf",
                source="s3://project-storage/rag/document/20261205T120000_11111111/a.pdf",
                file_size_bytes=1024,
            ),
            _sample_doc_dict(
                filename="b.md",
                file_type="md",
                mime_type="text/markdown",
                storage_key="rag/document/20261205T120000_22222222/b.md",
                source="s3://project-storage/rag/document/20261205T120000_22222222/b.md",
                file_size_bytes=512,
            ),
        ]

        created = await repo.create_documents(payload)

        assert len(created) == 2
        assert all(isinstance(doc, Document) for doc in created)
        assert created[0].filename == "a.pdf"
        assert created[0].file_type == "pdf"
        assert created[0].mime_type == "application/pdf"
        assert created[0].file_size_bytes == 1024
        assert created[0].storage_key == payload[0]["storage_key"]
        assert created[1].filename == "b.md"
        assert created[1].file_type == "md"
        assert created[1].mime_type == "text/markdown"
        assert created[1].file_size_bytes == 512

        mock_db.add_all.assert_called_once_with(created)
        mock_db.flush.assert_awaited_once()
        # Service layer owns transaction boundaries — repo must never commit or rollback
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()

    async def test_edge_empty_list_returns_empty_without_db_calls(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        created = await repo.create_documents([])

        assert created == []
        mock_db.add_all.assert_not_called()
        mock_db.flush.assert_not_awaited()
        mock_db.commit.assert_not_awaited()

    async def test_sad_flush_integrity_error_propagates_without_rollback(
        self, repo: IngestionRepository, mock_db: MagicMock
    ) -> None:
        mock_db.flush.side_effect = IntegrityError(
            "INSERT INTO ingestion.documents", {}, Exception("duplicate key")
        )

        with pytest.raises(IntegrityError):
            await repo.create_documents([_sample_doc_dict()])

        mock_db.add_all.assert_called_once()
        mock_db.flush.assert_awaited_once()
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()
