from pydantic import BaseModel
from chunckings.schema import DocumentChunk

class EmbeddedChunk(BaseModel):
    chunk: DocumentChunk
    vectors: list[float]
