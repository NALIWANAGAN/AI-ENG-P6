from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from botocore.exceptions import ClientError
from fastapi import HTTPException
import pytest
from sqlalchemy.exc import IntegrityError

from core.settings import settings
from rag.ingestion_pipeline.model import Document, IngestionStatus
from rag.ingestion_pipeline.repository import IngestionRepository
from rag.ingestion_pipeline.schema import (
    ConfirmUploadRequest,
    DocumentResponse,
    UploadUrlRequest,
    UploadUrlResponse,
)
from rag.ingestion_pipeline.service import (
    MAX_FILE_SIZE_BYTES,
    IngestionPipelineService,
)


def _not_found_error() -> ClientError:
    return ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}},
        "HeadObject",
    )


def _confirm_item(**overrides) -> ConfirmUploadRequest:
    key = overrides.pop(
        "storage_key",
        f"rag/document/20261205T120000_{uuid4().hex[:8]}/report.pdf",
    )
    data = {
        "source": f"s3://{settings.S3_BUCKET_NAME}/{key}",
        "filename": "report.pdf",
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "storage_key": key,
        "expires_in": 3600,
    }
    data.update(overrides)
    return ConfirmUploadRequest(**data)


def _hydrated_document(payload: dict) -> Document:
    now = datetime.now(timezone.utc)
    return Document(
        id=uuid4(),
        source=payload["source"],
        filename=payload["filename"],
        file_type=payload["file_type"],
        mime_type=payload["mime_type"],
        file_size_bytes=payload["file_size_bytes"],
        storage_key=payload["storage_key"],
        status=IngestionStatus.PENDING,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def mock_db() -> MagicMock:
    session = MagicMock()
    session.commit = AsyncMock(return_value=None)
    session.rollback = AsyncMock(return_value=None)
    return session


@pytest.fixture
def mock_repo(mock_db: MagicMock) -> MagicMock:
    repo = MagicMock(spec=IngestionRepository)
    repo.db = mock_db
    repo.create_documents = AsyncMock(
        side_effect=lambda docs: [_hydrated_document(d) for d in docs]
    )
    return repo


@pytest.fixture
def service(mock_repo: MagicMock) -> IngestionPipelineService:
    return IngestionPipelineService(ingestion_repo=mock_repo)


# =======================================================
# IngestionPipelineService.bulk_generate_upload_urls
# =======================================================


@pytest.mark.anyio
class TestBulkGenerateUploadUrls:
    async def test_happy_generates_presigned_urls_with_normalized_metadata(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = [
            "https://s3.example.test/signed-1",
            "https://s3.example.test/signed-2",
        ]
        uploads = [
            UploadUrlRequest(filename="Report.PDF", content_type="  Application/PDF  "),
            UploadUrlRequest(
                filename="metrics.xlsm",
                content_type="application/vnd.ms-excel.sheet.macroEnabled.12",
            ),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 2
        assert all(isinstance(r, UploadUrlResponse) for r in results)

        first, second = results
        assert first.filename == "Report.PDF"
        assert first.file_type == "pdf"
        assert first.mime_type == "application/pdf"
        assert first.storage_bucket == settings.S3_BUCKET_NAME
        assert first.storage_key == f"rag/document/{first.time_series}/Report.PDF"
        assert first.source == f"s3://{settings.S3_BUCKET_NAME}/{first.storage_key}"
        assert first.upload_url == "https://s3.example.test/signed-1"
        assert first.expires_in == settings.EXPIRES_IN

        assert second.filename == "metrics.xlsm"
        assert second.file_type == "xlsm"
        assert second.mime_type == "application/vnd.ms-excel.sheet.macroenabled.12"
        assert second.upload_url == "https://s3.example.test/signed-2"
        assert mock_s3_client.generate_presigned_url.await_count == 2

    async def test_happy_duplicate_filenames_in_same_batch_get_unique_storage_keys(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(filename="report.pdf", content_type="application/pdf"),
            UploadUrlRequest(filename="report.pdf", content_type="application/pdf"),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 2
        assert results[0].storage_key != results[1].storage_key
        assert results[0].source != results[1].source

    async def test_edge_sanitizes_path_traversal_in_filename(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(
                filename="../../etc/passwd.txt",
                content_type="text/plain",
            )
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 1
        assert ".." not in results[0].storage_key
        assert results[0].storage_key.endswith("/passwd.txt")

    async def test_edge_skips_invalid_mime_types_and_generates_urls_for_valid_files(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(filename="malware.exe", content_type="application/x-msdownload"),
            UploadUrlRequest(filename="notes.md", content_type="text/markdown"),
        ]

        results = await service.bulk_generate_upload_urls(uploads)

        assert len(results) == 1
        assert results[0].filename == "notes.md"
        assert results[0].file_type == "md"
        mock_s3_client.generate_presigned_url.assert_awaited_once()

    async def test_edge_extensionless_filename_uses_unknown_file_type(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [UploadUrlRequest(filename="README", content_type="text/plain")]

        results = await service.bulk_generate_upload_urls(uploads)

        assert results[0].file_type == "unknown"

    async def test_sad_all_invalid_mime_types_raises_422_without_calling_s3(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        uploads = [
            UploadUrlRequest(filename="archive.zip", content_type="application/zip"),
            UploadUrlRequest(filename="photo.bmp", content_type="image/bmp"),
        ]

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_generate_upload_urls(uploads)

        assert exc_info.value.status_code == 422
        mock_s3_client.generate_presigned_url.assert_not_awaited()

    async def test_sad_empty_upload_list_raises_422(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_generate_upload_urls([])

        assert exc_info.value.status_code == 422
        mock_s3_client.generate_presigned_url.assert_not_awaited()

    async def test_sad_s3_error_propagates(
        self,
        service: IngestionPipelineService,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = RuntimeError("S3 offline")
        uploads = [UploadUrlRequest(filename="doc.pdf", content_type="application/pdf")]

        with pytest.raises(RuntimeError, match="S3 offline"):
            await service.bulk_generate_upload_urls(uploads)


# =======================================================
# IngestionPipelineService.bulk_confirm_uploads
# =======================================================


@pytest.mark.anyio
class TestBulkConfirmUploads:
    async def test_happy_confirms_files_persists_and_commits(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.side_effect = [
            {"ContentLength": 2048},
            {"ContentLength": 512},
        ]
        item1 = _confirm_item(filename="report.pdf", file_type="pdf", mime_type="application/pdf")
        item2 = _confirm_item(filename="notes.md", file_type="md", mime_type="text/markdown")

        responses = await service.bulk_confirm_uploads([item1, item2])

        assert len(responses) == 2
        assert all(isinstance(r, DocumentResponse) for r in responses)
        assert responses[0].filename == "report.pdf"
        assert responses[0].file_size_bytes == 2048
        assert responses[0].status == IngestionStatus.PENDING
        assert responses[1].filename == "notes.md"
        assert responses[1].file_size_bytes == 512
        assert responses[1].status == IngestionStatus.PENDING

        mock_repo.create_documents.assert_awaited_once_with(
            [
                {
                    "source": item1.source,
                    "filename": item1.filename,
                    "file_type": item1.file_type,
                    "mime_type": item1.mime_type,
                    "file_size_bytes": 2048,
                    "storage_key": item1.storage_key,
                },
                {
                    "source": item2.source,
                    "filename": item2.filename,
                    "file_type": item2.file_type,
                    "mime_type": item2.mime_type,
                    "file_size_bytes": 512,
                    "storage_key": item2.storage_key,
                },
            ]
        )
        mock_db.commit.assert_awaited_once()
        mock_db.rollback.assert_not_awaited()

    async def test_edge_skips_missing_zero_and_oversized_files_and_keeps_exact_max_boundary(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        missing = _confirm_item(filename="missing.pdf")
        empty = _confirm_item(filename="empty.pdf")
        oversized = _confirm_item(filename="huge.pdf")
        at_limit = _confirm_item(filename="exact_max.pdf")

        mock_s3_client.head_object.side_effect = [
            _not_found_error(),
            {"ContentLength": 0},
            {"ContentLength": MAX_FILE_SIZE_BYTES + 1},
            {"ContentLength": MAX_FILE_SIZE_BYTES},
        ]

        responses = await service.bulk_confirm_uploads([missing, empty, oversized, at_limit])

        assert len(responses) == 1
        assert responses[0].filename == "exact_max.pdf"
        assert responses[0].file_size_bytes == MAX_FILE_SIZE_BYTES
        mock_repo.create_documents.assert_awaited_once()
        assert len(mock_repo.create_documents.await_args.args[0]) == 1
        mock_db.commit.assert_awaited_once()
        mock_db.rollback.assert_not_awaited()

    async def test_sad_no_valid_uploaded_files_raises_422_without_db_write(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.side_effect = [
            _not_found_error(),
            {"ContentLength": 0},
        ]

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_confirm_uploads([_confirm_item(), _confirm_item()])

        assert exc_info.value.status_code == 422
        mock_repo.create_documents.assert_not_awaited()
        mock_db.commit.assert_not_awaited()
        mock_db.rollback.assert_not_awaited()

    async def test_sad_integrity_error_rolls_back_and_raises_409(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_repo.create_documents.side_effect = IntegrityError(
            "INSERT INTO ingestion.documents", {}, Exception("uq_documents_storage_key")
        )

        with pytest.raises(HTTPException) as exc_info:
            await service.bulk_confirm_uploads([_confirm_item()])

        assert exc_info.value.status_code == 409
        mock_db.rollback.assert_awaited_once()
        mock_db.commit.assert_not_awaited()

    async def test_sad_unexpected_repo_error_rolls_back_and_reraises(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_repo.create_documents.side_effect = RuntimeError("DB connection dropped")

        with pytest.raises(RuntimeError, match="DB connection dropped"):
            await service.bulk_confirm_uploads([_confirm_item()])

        mock_db.rollback.assert_awaited_once()
        mock_db.commit.assert_not_awaited()

    async def test_sad_commit_error_rolls_back_and_reraises(
        self,
        service: IngestionPipelineService,
        mock_repo: MagicMock,
        mock_db: MagicMock,
        mock_s3_client: MagicMock,
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 1024}
        mock_db.commit.side_effect = RuntimeError("commit failed")

        with pytest.raises(RuntimeError, match="commit failed"):
            await service.bulk_confirm_uploads([_confirm_item()])

        mock_db.commit.assert_awaited_once()
        mock_db.rollback.assert_awaited_once()
