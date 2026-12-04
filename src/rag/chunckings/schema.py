from uuid import UUID

from pydantic import BaseModel, Field
from enum import Enum

# ====================
# PDF DOCUMENT
# ====================
class DocumentMetadata(BaseModel):
    source: str = Field(max_length=500, description="Chunk source.")
    page: int | None = Field(default=None, description="Chunk page.")
    path: str | None = Field(default=None, description="Hierarchical representation of chunk. e.g: Results > Model Comparison.")
    parent_id: UUID | None = Field(default=None, description="Chunk's parent id where this chunks under to.")
    prev_id: UUID | None = Field(default=None, description="Previous chunk neighbor for context expansion")
    next_id: UUID | None = Field(default=None, description="Next chunk neighbor for context expansion")
    content_hash: str | None = Field(default=None, description="skip re-ingesting unchanged files")


class AssetMetadata(BaseModel):
    bbox: list[int] = Field(default=[], description="Chunk's bounding boxes. Useful to navigate an image.")
    asset_id: str = Field(description="Format: source_asset_number: https://...Ann Frank_001")
    asset_key: str | None = Field(default=None, description="https//.../tbl_0003.png or gcs://... or /c/Users/.../image.png")


class DocumentChunk(BaseModel):
    id: UUID = Field(description="Chunk ID")
    document_id: UUID = Field(description="Document/File ID")
    type: str = Field(default="text", description="Chunk type: text | table | image") 
    embed_text: str | None = None
    content: str | None  = Field(default=None, description="Chunk content: text or table: <table>...</table>")
    metadata: DocumentMetadata
    asset_metadata: AssetMetadata | None = Field(default=None, description="Use only for image & scanned table assets.")
    # additional fields (improvements): version, ingested_at
    
    
class PDFTriage(str, Enum):
    """Use as triage for pdf file whether elements: table or image are found"""
    FAST_CHUNKING = "fast_chunking" # no table or image in pdf
    DOCLING_TABLE_ONLY = "pdf_table_only"
    DOCLING_IMAGE_ONLY = "pdf_image_only"
    DOCLING_IMAGE_TABLE = "pdf_image_table"
