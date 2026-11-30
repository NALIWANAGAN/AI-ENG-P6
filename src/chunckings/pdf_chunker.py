from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import uuid4
import asyncio
import base64
from io import BytesIO
from PIL import Image

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError
import tiktoken
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel
from llama_index.core.schema import BaseNode, Document as LIDocument, MetadataMode
from llama_index.node_parser.docling import DoclingNodeParser
from llama_index.readers.docling import DoclingReader

from chunckings.base import BaseChunker
from chunckings.schema import AssetMetadata, DocumentChunk, DocumentMetadata
from clients.openai_client import model_client
from core.settings import settings
import logging

_TABLE_LABELS = {DocItemLabel.TABLE.value}
_IMAGE_LABELS = {DocItemLabel.PICTURE.value, DocItemLabel.CHART.value}

MODEL_CLIENT_ERROR = (
    RateLimitError,
    InternalServerError,
    APITimeoutError,
    APIConnectionError,
)

logger = logging.getLogger(__name__)

class PDFChunker(BaseChunker):
    """Convert and chunk a PDF document into ``list[DocumentChunk]``."""

    def __init__(
        self,
        path: Path | str | None = None,
        do_ocr: bool = False,
        do_tbl_structure: bool = False,
        generate_picture_images: bool = False,
        image_scale: float = 2.0,
        source: str | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
    ):
        super().__init__(path=path, source=source)
        self.generate_picture_images = generate_picture_images
        opts = PdfPipelineOptions(
            do_ocr=do_ocr,
            do_table_structure=do_tbl_structure,
            generate_picture_images=generate_picture_images,
            images_scale=image_scale
        )
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
        tokenizer = OpenAITokenizer(
            tokenizer=tiktoken.get_encoding("cl100k_base"),
            max_tokens=max_tokens,
        )
        self.node_parser = DoclingNodeParser(
            chunker=HybridChunker(
                tokenizer=tokenizer,
                merge_peers=merge_peers,
            )
        )


    def chunk(
        self,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> list[DocumentChunk]:
        target_path = (
            path
            if path is not None
            else self.path
        )
        if target_path is None:
            raise ValueError("Provide a file path.")

        reader = DoclingReader(
            doc_converter=self.converter,
            export_type=DoclingReader.ExportType.JSON,
        )

        docs = reader.load_data(target_path)
        nodes = self.node_parser.get_nodes_from_documents(docs)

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
                content_hash=content_hash,
            )
            chunks.append(chunk)

        if self.generate_picture_images:
            image_tasks, asset_counter = self._extract_image_tasks(
                docs=docs,
                source=doc_source,
                asset_counter=asset_counter,
                content_hash=content_hash,
            )
            if image_tasks:
                image_chunks = self._run_async(self._describe_image_chunks(image_tasks))
                chunks.extend(image_chunks)

        return chunks


    def _node_to_chunk(
        self,
        node: BaseNode,
        source: str,
        asset_counter: int,
        content_hash: str | None = None,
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
            parent_id=self.to_uuid(
                node.source_node.node_id if node.source_node else None
            ),
            prev_id=self.to_uuid(
                node.prev_node.node_id if node.prev_node else None
            ),
            next_id=self.to_uuid(
                node.next_node.node_id if node.next_node else None
            ),
            content_hash=self.extract_content_hash(
                node=node,
                metadata=meta,
                content=content,
                content_hash=content_hash,
            ),
        )

        asset_metadata: AssetMetadata | None = None
        if chunk_type in ("table", "image"):
            asset_counter += 1
            preferred_labels = _TABLE_LABELS if chunk_type == "table" else _IMAGE_LABELS
            asset_metadata = AssetMetadata(
                bbox=self._extract_bbox(doc_items, preferred_labels=preferred_labels),
                asset_id=self._build_asset_id(
                    source=source,
                    content_hash=doc_metadata.content_hash,
                    asset_counter=asset_counter,
                ),
                asset_key=None,
            )

        chunk_id = self.to_uuid(node.node_id)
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


    def _extract_image_tasks(
        self,
        docs: list[LIDocument],
        source: str,
        asset_counter: int,
        content_hash: str | None = None,
    ) -> tuple[list[tuple[DocumentChunk, Image.Image]], int]:
        """Extract meaningful cropped PIL images from Docling JSON docs into image chunks."""
        image_tasks: list[tuple[DocumentChunk, Image.Image]] = []

        for li_doc in docs:
            dl_doc = DoclingDocument.model_validate_json(li_doc.get_content())
            parent_id = self.to_uuid(li_doc.doc_id)
            doc_hash = content_hash
            if doc_hash is None:
                if dl_doc.origin and dl_doc.origin.binary_hash is not None:
                    doc_hash = str(dl_doc.origin.binary_hash)
                else:
                    doc_hash = li_doc.hash

            for pic in dl_doc.pictures:
                pil_img = pic.get_image(dl_doc)
                if pil_img is None or not self._is_meaningful_image(pil_img):
                    continue

                page: int | None = None
                bbox: list[int] = []
                if pic.prov:
                    prov = pic.prov[0]
                    page = int(prov.page_no)
                    if prov.bbox is not None:
                        bbox = [
                            round(prov.bbox.l),
                            round(prov.bbox.t),
                            round(prov.bbox.r),
                            round(prov.bbox.b),
                        ]

                caption = pic.caption_text(dl_doc).strip() or None
                asset_counter += 1
                img_chunk = DocumentChunk(
                    id=uuid4(),
                    type="image",
                    embed_text=caption,
                    content=caption,
                    metadata=DocumentMetadata(
                        source=source,
                        page=page,
                        path=None,
                        parent_id=parent_id,
                        content_hash=doc_hash,
                    ),
                    asset_metadata=AssetMetadata(
                        bbox=bbox,
                        asset_id=self._build_asset_id(
                            source=source,
                            content_hash=doc_hash,
                            asset_counter=asset_counter,
                        ),
                        asset_key=None,
                    ),
                )
                image_tasks.append((img_chunk, pil_img))

        return image_tasks, asset_counter


    def _run_async(self, coro: Any) -> Any:
        """Run an async coroutine safely from both normal scripts and Jupyter notebooks."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()


    async def _describe_image_chunks(
        self,
        image_tasks: list[tuple[DocumentChunk, Image.Image]],
        vlm_client: AsyncOpenAI | None = None,
        vlm_name: str = settings.VLM_MODEL_NAME,
        max_concurrency: int = 5
    ) -> list[DocumentChunk]:
        """Pass a cropped image to VLM to generate description."""
        sem = asyncio.Semaphore(max_concurrency) # allow 5 concurrency throughput
        owns_client = vlm_client is None
        client = (
            AsyncOpenAI(
                base_url=str(model_client.base_url),
                api_key=model_client.api_key,
            )
            if owns_client
            else vlm_client
        )

        async def _enrich(chunk: DocumentChunk, img: Image.Image) -> DocumentChunk | None:
            if not self._is_meaningful_image(img):
                return None

            b64 = self._encode_png_b64(img)
            caption = chunk.content.strip() if chunk.content else None
            context_hint = f"Section: {chunk.metadata.path or 'No section belong.'}"
            if caption:
                context_hint += f"\nCaption: {caption}"

            async with sem:
                try:
                    vlm_res = await client.chat.completions.create(
                        model=vlm_name,
                        temperature=0.0,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": (
                                            f"{context_hint}\n\n"
                                            "Describe this figure for search retrieval."
                                            "Your description will be use as embedding."
                                            "Identify the chart/diagram/etc..., transcribe all key labels, "
                                            "metrics, and entities, and state the main takeaway in 3-5 concise sentences."
                                            "Use a strong keyword for strong semantic search."
                                            "Respond only with your raw description, NO opening/closing remarks."
                                        ),
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                                    },
                                ],
                            }
                        ],
                    )

                    raw_content = vlm_res.choices[0].message.content
                    description = (raw_content or "").strip() or caption
                    if description:
                        chunk.content = description
                        parts = [
                            p
                            for p in (
                                chunk.metadata.path,
                                caption if caption and caption != description else None,
                                description,
                            )
                            if p
                        ]
                        chunk.embed_text = "\n".join(parts)
                    return chunk
                except MODEL_CLIENT_ERROR as exc:
                    logger.error("LLM provider error. Either rate limit, malformed api or server error. Check: %s", type(exc).__name__)
                    raise

        try:
            res = await asyncio.gather(*(_enrich(chunk, img) for chunk, img in image_tasks))
        finally:
            if owns_client:
                await client.close()

        return [r for r in res if r is not None]
        
        
    def _encode_png_b64(self, img: Image.Image) -> str:
        buf = BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")    
        
        
    def _is_meaningful_image(
        self, img: Image.Image, 
        min_px: int = 100, max_ratio: float = 10.0
    ) -> bool:
        w, h = img.size
        if w < min_px or h < min_px:
            return False
        return max(w / h, h / w) <= max_ratio


    def _build_asset_id(
        self,
        source: str,
        content_hash: str | None,
        asset_counter: int,
    ) -> str:
        """Build a bucket-safe asset ID: ``{slug}_{short_hash}_{counter:03d}``."""
        raw_path = (
            unquote(urlparse(source).path)
            if source.startswith(("http://", "https://"))
            else source
        )
        filename = raw_path.replace("\\", "/").rsplit("/", 1)[-1]
        stem = Path(filename).stem if filename else ""
        slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:40] or "doc"
        short_hash = re.sub(r"[^a-z0-9]", "", (content_hash or "").lower())[:12]
        if short_hash:
            return f"{slug}_{short_hash}_{asset_counter:03d}"
        return f"{slug}_{asset_counter:03d}"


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
