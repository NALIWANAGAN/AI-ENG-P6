from pydantic import BaseModel
from rag.chunkings.schema import DocumentChunk

class EmbeddedChunk(BaseModel):
    chunk: DocumentChunk
    vectors: list[float]
