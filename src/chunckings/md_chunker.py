import hashlib
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from llama_index.core import Document
from transformers import AutoTokenizer
from chunckings.base import BaseChunker
from pathlib import Path
from chunckings.base import BaseChunker
from chunckings.schema import DocumentChunk, DocumentMetadata
from llama_index.core.schema import BaseNode, MetadataMode
from liteparse.parser import LiteParse
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

class MDChunker(BaseChunker):
    def __init__(self, path: Path | str = None, source: Path | str = None):
        super().__init__(path=path, source=source)
        self.parser = LiteParse(
            output_format="markdown",
            image_mode="off",
            ocr_enabled=False
        )
        
        
    def chunk(
        self,
        chunker: AutoTokenizer | None = None,
        path: Path | str | None = None,
        source: str | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 50
    ) -> list[DocumentChunk]:
        target_path = (
            path
            if path is not None
            else self.path
        )
        if target_path is None:
            raise ValueError("Pass a file path to __init__ or chunk().")
        
        resolved_source = source if source is not None else (
            self.source if path is None and self.source is not None else str(target_path)
        )
        doc_source = resolved_source[:500]
        
        result = self.parser.parse(str(path))
        doc = Document(
            text=result.text,
            metadata={
                "source": doc_source, 
                "total_pages": result.total_pages
            },
        )
        nodes = self._pipeline(
            tokenizer=chunker,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        ).run(documents=[doc])
        
        chunks: list[DocumentChunk] = []
        for node in nodes:
            chunk = self._node_to_chunk(
                node=node,
                source=doc_source,
            )
            chunks.append(chunk)

        return chunks

    def chunker(
        self,
        tokenizer: str | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
    ) -> AutoTokenizer:
        """Uses the embedding model's tokenizer so chunks never silently truncate."""
        if tokenizer is None:
            raise ValueError("Pass your model's tokenizer.")
        return AutoTokenizer.from_pretrained(tokenizer)


    def _node_to_chunk(
        self, 
        node: BaseNode,
        source: str,
    ) -> DocumentChunk:
        meta = node.metadata or {}
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        embed_text = self._build_embed_text(
            content=content, metadata=meta
        )
        headings = meta.get("headings")
        hierarchy_path = (
            " > ".join(str(h) for h in headings if h)
            if isinstance(headings, list) and any(headings)
            else None
        )
        
        doc_metadata = DocumentMetadata(
            source=source,
            page=1, # md has 1 page only
            path=hierarchy_path,
            parent_id=self._to_uuid(
                node.source_node.node_id if node.source_node else None
            ),
            prev_id=self._to_uuid(
                node.prev_node.node_id if node.prev_node else None
            ),
            next_id=self._to_uuid(
                node.next_node.node_id if node.next_node else None
            ),
            content_hash=self._extract_content_hash(
                node=node,
                metadata=meta,
                content=content
            )
        )
        
        chunk_id = self._to_uuid(node.node_id)
        assert chunk_id is not None

        chunk = DocumentChunk(
            id=chunk_id,
            type="text",
            embed_text=embed_text,
            content=content or None,
            metadata=doc_metadata,
            asset_metadata=None, # md file doesn't have assets
        )
        return chunk


    def _pipeline(
        self,
        tokenizer: AutoTokenizer | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 50,
    ) -> IngestionPipeline:
        return IngestionPipeline(
            transformations=[
                MarkdownNodeParser(),
                SentenceSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    tokenizer=tokenizer.encode if tokenizer else None
                )
            ]
        )


    def _to_uuid(self, raw_id: str | None) -> UUID | None:
        if raw_id is None:
            return None
        try:
            return UUID(raw_id)
        except ValueError:
            return uuid5(NAMESPACE_URL, raw_id)


    def _build_embed_text(
        self, content: str, metadata: dict[str, any]
    ) -> str | None:
        headings = metadata.get("headings") or []
        header = " > ".join(str(h) for h in headings if h)

        parts = [p for p in (header, content) if p]
        return "\n".join(parts) if parts else None
        
        
    def _extract_content_hash(
        self,
        node: BaseNode,
        metadata: dict[str, Any],
        content: str,
    ) -> str:
        origin = metadata.get("origin")
        if isinstance(origin, dict) and origin.get("binary_hash") is not None:
            return str(origin["binary_hash"])
        if node.source_node is not None and node.source_node.hash:
            return node.source_node.hash
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    