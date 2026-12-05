from datetime import datetime, timezone
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, HTTPException
from sqlalchemy.exc import IntegrityError

from core.settings import settings
from database.s3_service import S3StorageService
from rag.embeddings.dedup import Deduplication
from rag.ingestion_pipeline.repository import IngestionRepository
from rag.ingestion_pipeline.schema import (
    ConfirmUploadRequest,
    DocumentResponse,
    UploadUrlRequest,
    UploadUrlResponse,
)

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


class IngestionPipelineService:
    def __init__(
        self,
        ingestion_repo: IngestionRepository = Depends(),
    ):
        self.ingestion_repo = ingestion_repo
        self.db = ingestion_repo.db
        self.s3 = S3StorageService()
        self.dedup = Deduplication()

    # =============================================================================
    # BULK GENERATE UPLOAD SIGNED URLs
    # =============================================================================
    async def bulk_generate_upload_urls(
        self, uploads: list[UploadUrlRequest]
    ) -> list[UploadUrlResponse]:
        """
        Generate presigned upload URLs using S3 service.
        Skips database persistence until uploads are confirmed.
        """
        invalid_files: list[UploadUrlRequest] = []
        valid_files: list[UploadUrlRequest] = []

        for file in uploads:
            try:
                file.validate_content_type()
                file.content_type = file.content_type.lower().strip()
                valid_files.append(file)
            except ValueError:
                logger.warning("Invalid file content type found: %s", file.content_type)
                invalid_files.append(file)

        if not valid_files:
            raise HTTPException(
                status_code=422,
                detail="File types are invalid.",
            )

        results: list[UploadUrlResponse] = []

        for file in valid_files:
            logger.info("Generating signed upload URL for %s.", file.filename)
            time_series = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
            obj_key = self._generate_obj_key(filename=file.filename, time_series=time_series)
            file_type = Path(file.filename).suffix.lower().lstrip(".") or "unknown"
            source = f"s3://{settings.S3_BUCKET_NAME}/{obj_key}"
            upload_url = await self.s3.generate_upload_url(
                object_key=obj_key,
                content_type=file.content_type,
                expires_in=settings.EXPIRES_IN,
            )

            results.append(
                UploadUrlResponse(
                    source=source,
                    filename=file.filename,
                    file_type=file_type,
                    mime_type=file.content_type,
                    time_series=time_series,
                    storage_bucket=settings.S3_BUCKET_NAME,
                    storage_key=obj_key,
                    upload_url=upload_url,
                    expires_in=settings.EXPIRES_IN,
                )
            )

        return results

    # =============================================================================
    # BULK CONFIRM UPLOADED DOCUMENTS
    # =============================================================================
    async def bulk_confirm_uploads(
        self, uploads: list[ConfirmUploadRequest]
    ) -> list[DocumentResponse]:
        """
        Confirm uploaded files in S3 and persist Document records in Postgres.
        1. Validate object existence and byte size via S3 HEAD.
        2. Insert Document rows via repository and commit (rollback on failure).
        """
        uploaded_files: list[dict] = []
        for file in uploads:
            byte_size = await self.s3.get_file_byte_size(
                object_key=file.storage_key
            )

            if byte_size is not None and 0 < byte_size <= MAX_FILE_SIZE_BYTES:
                logger.info("File confirmed in S3: %s (%d bytes)", file.storage_key, byte_size)
                uploaded_files.append(
                    {
                        "source": file.source,
                        "filename": file.filename,
                        "file_type": file.file_type,
                        "mime_type": file.mime_type,
                        "file_size_bytes": byte_size,
                        "storage_key": file.storage_key,
                    }
                )
            else:
                logger.info("Skipping file not found or invalid size: %s", file.storage_key)

        if not uploaded_files:
            raise HTTPException(
                status_code=422,
                detail="No valid uploaded files found in storage.",
            )

        try:
            created_docs = await self.ingestion_repo.create_documents(uploaded_files)
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            logger.warning("Duplicate storage_key during bulk confirm: %s", exc)
            raise HTTPException(
                status_code=409,
                detail="One or more uploaded files have already been confirmed.",
            ) from exc
        except Exception:
            await self.db.rollback()
            logger.exception("Failed to persist confirmed uploads.")
            raise

        return [DocumentResponse.model_validate(doc) for doc in created_docs]

    # =============================================================================
    # HELPER METHODS
    # =============================================================================
    def _generate_obj_key(self, filename: str, time_series: str) -> str:
        return f"rag/document/{time_series}/{Path(filename).name}"
