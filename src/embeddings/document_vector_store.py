from core.settings import settings
from chunckings.schema import DocumentChunk
from llama_index.core.schema import TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from clients.qdrant_client import qdrant_client

import logging
logger = logging.getLogger(__name__)


class VectorStoreService:
    @retry(
        retry_if_exception_type=retry_if_exception_type((
            httpx.TimeoutException,
            httpx.NetworkError,
            ConnectionError
        )),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=10),  # Waits 2s, 4s, 8s
        reraise=True,
    )
    async def upsert(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        vector_name: str,
        text_key: str = "embed_text",
        collection_name: str = settings.APP_NAME + " Prototype",
    ):
        try:
            """Upsert document chunk with their vector embeddings."""
            vector_store = QdrantVectorStore(
                aclient=qdrant_client(), # async qdrant
                collection_name=collection_name,
                dense_vector_name=vector_name,
                text_key=text_key
            )
            
            # convert chunks into nodes
            nodes = [
                TextNode(
                    id=chunk.id,
                    embedding=vector,
                    text=chunk.embed_text or chunk.content or "",
                    metadata=chunk.metadata,
                    asset_metadata=chunk.asset_metadata,
                )
                for _, (chunk, vector) in enumerate(zip(chunks, vectors))
            ]

            await vector_store.async_add(nodes)
            logger.info(f"[INFO] Vector database upserted {len(nodes)} nodes for in collection={collection_name}")
        
        except Exception as exc:
            logger.error(
                "Internal server error. Check: %s",
                type(exc).__name__,
            )
