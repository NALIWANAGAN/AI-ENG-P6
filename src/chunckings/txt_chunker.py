import hashlib
import re
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import tiktoken
from llama_index.core import Document
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode, MetadataMode

from chunckings.base import BaseChunker
from chunckings.schema import DocumentChunk, DocumentMetadata

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class TXTChunker(BaseChunker):
    def __init__(
        self,
        semantic_chunker: BaseEmbedding | None = None,
        path: Path | str | None = None,
        source: str | None = None,
    ):
        super().__init__(path=path, source=source)
        self.semantic_chunker = semantic_chunker
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def chunk(
        self,
        path: Path | str | None = None,
        source: str | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 50,
    ) -> list[DocumentChunk]:
        target_path = path if path is not None else self.path
        if target_path is None:
            raise ValueError("Provide a file path.")

        resolved_source = source if source is not None else (
            self.source if path is None and self.source is not None else str(target_path)
        )
        doc_source = resolved_source[:500]

        file_path = Path(target_path)
        total_pages = 1
        if file_path.suffix.lower() in (".txt", ".text"):
            text = file_path.read_text(encoding="utf-8")
        else:
            file_content = file_path.read_text(encoding="utf-8")
            text = " ".join(file_content.splitlines())

        if not text.strip():
            return []

        doc = Document(
            text=text,
            metadata={
                "source": doc_source,
                "total_pages": total_pages,
            },
        )
        nodes = self._pipeline(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ).run(documents=[doc])

        chunks: list[DocumentChunk] = []
        for node in nodes:
            chunk = self._node_to_chunk(
                node=node,
                source=doc_source,
            )
            chunks.append(chunk)

        # properly link metadata prev/next node to correct node
        # so the first prev node[0] will equal to None,
        # and the first next node[0] will equal to the next node
        # None  <--  [ A ]  <-->  [ B ]  <-->  [ C ]  -->  None
        for i, chunk in enumerate(chunks):
            chunk.metadata.prev_id = chunks[i - 1].id if i > 0 else None
            chunk.metadata.next_id = chunks[i + 1].id if i < len(chunks) - 1 else None

        return chunks
        
    def _node_to_chunk(
        self,
        node: BaseNode,
        source: str,
    ) -> DocumentChunk:
        meta = node.metadata or {}
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        embed_text = content or None
        doc_metadata = DocumentMetadata(
            source=source,
            page=1, # txt has only 1 page
            path=None,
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
        
        return DocumentChunk(
            id=chunk_id,
            type="text",
            embed_text=embed_text,
            content=content or None,
            metadata=doc_metadata,
            asset_metadata=None, # text file doesn't have assets
        )


    def _pipeline(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 50,
        buffer_size: int = 1,
        breakpoint_percentile_threshold: int = 95,
    ) -> IngestionPipeline:
        transformations = []
        if self.semantic_chunker is not None:
            transformations.append(
                SemanticSplitterNodeParser(
                    buffer_size=buffer_size,
                    breakpoint_percentile_threshold=breakpoint_percentile_threshold,
                    embed_model=self.semantic_chunker,
                    sentence_splitter=self._regex_sentence_splitter,
                )
            )
        transformations.append(
            SentenceSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunking_tokenizer_fn=self._regex_sentence_splitter,
                tokenizer=self.tokenizer.encode,
            )
        )
        return IngestionPipeline(transformations=transformations)


    def _regex_sentence_splitter(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        return [txt for txt in SENTENCE_SPLIT_RE.split(text) if txt]


    def _to_uuid(self, raw_id: str | None) -> UUID | None:
        if raw_id is None:
            return None
        try:
            return UUID(raw_id)
        except ValueError:
            return uuid5(NAMESPACE_URL, raw_id)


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
    