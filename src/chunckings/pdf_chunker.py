import hashlib
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc.labels import DocItemLabel
from llama_index.core.schema import BaseNode, MetadataMode
from llama_index.node_parser.docling import DoclingNodeParser
from llama_index.readers.docling import DoclingReader

from chunckings.base import BaseChunker
from chunckings.schema import AssetMetadata, DocumentChunk, DocumentMetadata

_TABLE_LABELS = {DocItemLabel.TABLE.value}
_IMAGE_LABELS = {DocItemLabel.PICTURE.value, DocItemLabel.CHART.value}


class PDFChunker(BaseChunker):
    """Convert and chunk a PDF document into ``list[DocumentChunk]``."""

    def __init__(
        self,
        path: Path | str | None = None,
        do_ocr: bool = False,
        do_tbl_structure: bool = True,
        source: str | None = None,
    ):
        super().__init__(path=path, source=source)
        opts = PdfPipelineOptions(
            do_ocr=do_ocr,
            do_table_structure=do_tbl_structure,
        )
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )


    def chunk(
        self,
        chunker: DoclingNodeParser | None = None,
        path: Path | str | None = None,
        source: str | None = None,
    ) -> list[DocumentChunk]:
        target_path = (
            path
            if path is not None
            else self.path
        )
        if target_path is None:
            raise ValueError("Pass a file path to __init__ or chunk().")

        reader = DoclingReader(
            doc_converter=self.converter,
            export_type=DoclingReader.ExportType.JSON,
        )

        docs = reader.load_data(target_path)
        node_parser = chunker or DoclingNodeParser()
        nodes = node_parser.get_nodes_from_documents(docs)

        resolved_source = source if source is not None else (
            self.source if path is None and self.source is not None else str(target_path)
        )
        doc_source = resolved_source[:500]
        chunks: list[DocumentChunk] = []
        asset_counter = 0

        for node in nodes:
            chunk, asset_counter = self._node_to_chunk(
                node=node,
                source=doc_source,
                asset_counter=asset_counter,
            )
            chunks.append(chunk)

        return chunks


    def chunker(
        self,
        tokenizer: str | BaseTokenizer | Any | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
    ) -> DoclingNodeParser:
        """Uses the embedding model's tokenizer so chunks never silently truncate."""
        if tokenizer is None:
            raise ValueError("Pass your model's tokenizer.")

        if isinstance(tokenizer, BaseTokenizer):
            resolved_tokenizer = tokenizer
        elif isinstance(tokenizer, str):
            resolved_tokenizer = HuggingFaceTokenizer.from_pretrained(
                model_name=tokenizer,
                max_tokens=max_tokens,
            )
        else:
            resolved_tokenizer = HuggingFaceTokenizer(
                tokenizer=tokenizer,
                max_tokens=max_tokens,
            )

        hybrid_chunker = HybridChunker(
            tokenizer=resolved_tokenizer,
            merge_peers=merge_peers,
        )

        return DoclingNodeParser(chunker=hybrid_chunker)


    def _node_to_chunk(
        self,
        node: BaseNode,
        source: str,
        asset_counter: int,
    ) -> tuple[DocumentChunk, int]:
        meta = node.metadata or {}
        doc_items: list[dict[str, Any]] = meta.get("doc_items") or []

        chunk_type = self._resolve_chunk_type(doc_items)
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        embed_text = self._build_embed_text(
            chunk_type=chunk_type,
            content=content,
            metadata=meta,
        )

        headings = meta.get("headings")
        hierarchy_path = (
            " > ".join(str(h) for h in headings if h)
            if isinstance(headings, list) and any(headings)
            else None
        )

        doc_metadata = DocumentMetadata(
            source=source,
            page=self._extract_page(doc_items),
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
                content=content,
            ),
        )

        asset_metadata: AssetMetadata | None = None
        if chunk_type in ("table", "image"):
            asset_counter += 1
            preferred_labels = _TABLE_LABELS if chunk_type == "table" else _IMAGE_LABELS
            asset_metadata = AssetMetadata(
                bbox=self._extract_bbox(doc_items, preferred_labels=preferred_labels),
                asset_id=f"{source}_{asset_counter:03d}",
                asset_key=None,
            )

        chunk_id = self._to_uuid(node.node_id)
        assert chunk_id is not None

        chunk = DocumentChunk(
            id=chunk_id,
            type=chunk_type,
            embed_text=embed_text,
            content=content or None,
            metadata=doc_metadata,
            asset_metadata=asset_metadata,
        )
        return chunk, asset_counter


    def _to_uuid(self, raw_id: str | None) -> UUID | None:
        if raw_id is None:
            return None
        try:
            return UUID(raw_id)
        except ValueError:
            return uuid5(NAMESPACE_URL, raw_id)


    def _resolve_chunk_type(self, doc_items: list[dict[str, Any]]) -> str:
        labels = {item.get("label") for item in doc_items if isinstance(item, dict)}
        if labels & _TABLE_LABELS:
            return "table"
        if labels & _IMAGE_LABELS:
            return "image"
        return "text"


    def _extract_page(self, doc_items: list[dict[str, Any]]) -> int | None:
        for item in doc_items:
            if not isinstance(item, dict):
                continue
            for prov in item.get("prov") or []:
                if isinstance(prov, dict) and prov.get("page_no") is not None:
                    return int(prov["page_no"])
        return None


    def _extract_bbox(
        self,
        doc_items: list[dict[str, Any]],
        preferred_labels: set[str] | None = None,
    ) -> list[int]:
        dict_items = [item for item in doc_items if isinstance(item, dict)]
        if preferred_labels:
            ordered_items = [
                item for item in dict_items if item.get("label") in preferred_labels
            ] + [
                item for item in dict_items if item.get("label") not in preferred_labels
            ]
        else:
            ordered_items = dict_items

        for item in ordered_items:
            for prov in item.get("prov") or []:
                bbox = prov.get("bbox") if isinstance(prov, dict) else None
                if isinstance(bbox, dict) and all(
                    k in bbox for k in ("l", "t", "r", "b")
                ):
                    return [
                        round(bbox["l"]),
                        round(bbox["t"]),
                        round(bbox["r"]),
                        round(bbox["b"]),
                    ]
        return []


    def _build_embed_text(
        self,
        chunk_type: str,
        content: str,
        metadata: dict[str, Any],
    ) -> str | None:
        headings = metadata.get("headings") or []
        captions = metadata.get("captions") or []

        header = " > ".join(str(h) for h in headings if h)
        caption = "\n".join(str(c) for c in captions if c)

        if chunk_type == "image":
            image_caption = caption or content
            parts = [p for p in (header, image_caption) if p]
        elif chunk_type == "table":
            table_caption = caption if caption and caption not in content else ""
            parts = [p for p in (header, table_caption, content) if p]
        else:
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
