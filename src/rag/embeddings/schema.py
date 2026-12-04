from pydantic import BaseModel
from rag.chunckings.schema import DocumentChunk

class EmbeddedChunk(BaseModel):
    chunk: DocumentChunk
    vectors: list[float]
