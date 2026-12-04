from fastapi import APIRouter, Depends
from rag.ingestion_pipeline.schema import (
    UploadUrlResponse, UploadUrlRequest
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
    return service.bulk_generate_upload_urls(uploads=request)
