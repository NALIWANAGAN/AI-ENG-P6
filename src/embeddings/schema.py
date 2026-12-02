from pydantic import BaseModel
from chunckings.schema import DocumentChunk

class EmbeddedChunk(BaseModel):
    chunks: DocumentChunk
    vectors: list[float]
