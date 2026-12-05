from fastapi import APIRouter, Depends
from rag.ingestion_pipeline.schema import (
    UploadUrlResponse, UploadUrlRequest,
    DocumentResponse, ConfirmUploadRequest
)
from rag.ingestion_pipeline.service import IngestionPipelineService

router = APIRouter(
    prefix="/api",
    tags=[
        "Generate signed upload URLs",
        "Confirm upload files",
        "Run ingestion pipeline in background",    
    ]
)


@router.post(
    "/signed-upload-urls",
    response_model=list[UploadUrlResponse],
    status_code=201,
    description=(
        "Generate upload URL's using S3 service"
        "Generating upload URLs early. Skipping database save."
    ),
)
async def bulk_generate_upload_urls(
    request: list[UploadUrlRequest],
    service: IngestionPipelineService = Depends()
):
    return await service.bulk_generate_upload_urls(uploads=request)


@router.post(
    "/confirm-uploads",
    response_model=list[DocumentResponse],
    status_code=201,
    description=(
        "Confirm uploaded files in S3 and persist Document records in Postgres."
    ),
)
async def bulk_confirm_uploads(
    request: list[ConfirmUploadRequest],
    service: IngestionPipelineService = Depends()
):
    return await service.bulk_confirm_uploads(uplodas=request)
