from core.settings import settings
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from llama_index.vector_stores.qdrant import QdrantVectorStore
from embeddings.schema import EmbeddedChunk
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


class DocumentVectorStore:
    def __init__(
        self,
        vector_name: str,
        collection_name: str = f"{settings.APP_NAME}_prototype",
        text_key: str = "content",
    ):
        self.collection_name = collection_name
        self.vector_store = QdrantVectorStore(
            aclient=qdrant_client(),
            collection_name=collection_name,
            dense_vector_name=vector_name,
            text_key=text_key,
        )
        
        
    def _to_node(self, document: EmbeddedChunk) -> TextNode:
        """Construct text node to store."""
        chunk = document.chunk
        metadata = document.chunk.metadata.model_dump(mode="json")
        metadata["chunk_type"] = chunk.type
        metadata["embed_text"] = chunk.embed_text
        metadata["document_id"] = chunk.document_id # to trace document origin
        if chunk.asset_metadata is not None:
            metadata["asset_metadata"] = chunk.asset_metadata.model_dump(mode="json")
        
        # Map chunk links to LlamaIndex native relationships
        relationships = {}
        if chunk.metadata.parent_id:
            relationships[NodeRelationship.PARENT] = RelatedNodeInfo(node_id=str(chunk.metadata.parent_id))
        if chunk.metadata.prev_id:
            relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id=str(chunk.metadata.prev_id))
        if chunk.metadata.next_id:
            relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id=str(chunk.metadata.next_id))
            
        # convert chunks into nodes
        return TextNode(
            id_=str(chunk.id),
            embedding=document.vectors,
            text=chunk.content or chunk.embed_text  or "",
            metadata=metadata,
            relationships=relationships,
        )
        
        
    @retry(
        retry=retry_if_exception_type((
            httpx.TimeoutException,
            httpx.NetworkError,
            ConnectionError
        )),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=10),  # Waits 2s, 4s, 8s
        reraise=True,
    )
    async def upsert(self, embedded_chunks: list[EmbeddedChunk]) -> None :
        if embedded_chunks is None:
            logger.info("[INFO] Nothing to store.")
            return 
        try:
            """Upsert document chunk with their vector embeddings."""
            nodes = [self._to_node(emb) for emb in embedded_chunks]            
            await self.vector_store.async_add(nodes)
            logger.info(f"[INFO] Vector database upserted {len(nodes)} nodes for in collection={self.collection_name}")
        except Exception as exc:
            logger.error("Upsert of embedded documents failed. Check: %s",type(exc).__name__,)
            raise
