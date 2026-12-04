from fastapi import Depends, HTTPException
from rag.ingestion_pipeline.schema import (
    UploadUrlRequest, UploadUrlResponse,
    ConfirmUploadRequest
)
from rag.ingestion_pipeline.repository import IngestionRepository
from database.s3_service import S3StorageService
from uuid import uuid4
from pathlib import Path
from core.settings import settings
import logging

logger = logging.getLogger(__name__)

class IngestionPipelineService:
    def __init__(
        self, 
        ingestion_repo: IngestionRepository = Depends()
    ):
        self.ingestion_repo = ingestion_repo
        self.s3 = S3StorageService()


    # =============================================================================
    # BULK GENERATE UPLOAD SIGNED URLs
    # =============================================================================
    async def bulk_generate_upload_urls(
        self, uploads: list[UploadUrlRequest]
    ) -> list[UploadUrlResponse] | None:
        """
        Generate upload URL's using S3 service
        Generating upload URLs early. Skipping database save
        """
        invalid_files = []
        valid_files: list[UploadUrlRequest] = []
        # separate valid and invalid files
        for file in uploads:
            try:
                file.validate_content_type()
                file.content_type = file.content_type.lower().strip()
                valid_files.append(file)
            except ValueError as _:
                logger.warning(f"Invalid file content type found: {file.content_type}")
                invalid_files.append(file)
            
            
        if len(valid_files) < 1:
            raise HTTPException(
                status_code=422,
                detail="File types are invalid.",
            )            
        
        results: list[UploadUrlResponse] = []
        
        for file in valid_files:
            logger.info("Generating signed upload URLs.")
            document_id = uuid4()
            obj_key = self._generate_obj_key(filename=file.filename, document_id=str(document_id))
            upload_url = await self.s3.generate_upload_url(
                object_key=obj_key,
                content_type=file.content_type,
                expires_in=settings.EXPIRES_IN,
            )

            results.append(UploadUrlResponse(
                filename=file.filename,
                document_id=document_id,
                storage_bucket=settings.S3_BUCKET_NAME,
                storage_key=obj_key,
                upload_url=upload_url,
                expires_in=settings.EXPIRES_IN
            ))
            
        return results
          
            
    # =============================================================================
    # HELPER METHODS
    # =============================================================================
    def _generate_obj_key(self, filename: str, document_id: str) -> str:
        return f"rag/document/{document_id}/{Path(filename).name}"
