import logging
from pathlib import Path
from uuid import UUID

import pymupdf
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from rag.chunkings.base import BaseChunker
from rag.chunkings.code_chunker import CodeChunker, EXT_TO_LANG
from rag.chunkings.md_chunker import MDChunker
from rag.chunkings.pdf_chunker import PDFChunker
from rag.chunkings.schema import DocumentChunk, PDFTriage
from rag.chunkings.txt_chunker import TXTChunker
from rag.chunkings.tabular_chunker import TabularChunker
from core.settings import settings
from rag.ingestions.loader import LoadedFile

logger = logging.getLogger(__name__)

MD_EXTENSIONS: frozenset[str] = frozenset({"md", "markdown"})
TXT_EXTENSIONS: frozenset[str] = frozenset({"txt", "text", "log"})
TABULAR_EXTENSIONS: frozenset[str] = frozenset({"xlsx", "xlsm", "csv", "tsv"})
CODE_EXTENSIONS: frozenset[str] = frozenset(ext.lstrip(".") for ext in EXT_TO_LANG)
SUPPORTED_EXTENSIONS: frozenset[str] = (
    frozenset({"pdf"})
    | MD_EXTENSIONS
    | TXT_EXTENSIONS
    | TABULAR_EXTENSIONS
    | CODE_EXTENSIONS
)


class FactoryChunker:
    def __init__(self, max_tokens: int = 512, merge_peers: bool = True):
        # Load the heavy Docling models once so they are reused across ingestions
        self.docling_image_table = PDFChunker(
            do_ocr=True,
            do_tbl_structure=True,
            generate_picture_images=True,
            image_scale=2.0,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
        )
        self.docling_image_only = PDFChunker(
            do_ocr=True,
            generate_picture_images=True,
            image_scale=2.0,
            do_tbl_structure=False,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
        )
        self.docling_table_only = PDFChunker(
            do_ocr=False,
            do_tbl_structure=True,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
        )
        self.md_chunker = MDChunker()
        self.txt_chunker = TXTChunker(
            semantic_chunker=HuggingFaceEmbedding(
                model_name="BAAI/bge-small-en-v1.5", # 512 token
                device="cpu"
            )
        )
        self.code_chunker = CodeChunker()
        self.tabular_chunker = TabularChunker(
                            max_tokens=512,
                            table_format="markdown",
                            duckdb_path=settings.DUCKDB_NAME,
                            extract_images=True
                        )


    def detect_file_type(self, file: Path | str) -> str:
        """Detect file type from extension."""
        file_path = Path(file)
        suffix = file_path.suffix.lower().lstrip(".")
        return suffix if suffix else "unknown"


    def pdf_triage(self, file: Path | str) -> PDFTriage:
        """Identify tables or images in a PDF to route to the right chunker."""
        if self.detect_file_type(file) != "pdf":
            logger.error("pdf_triage expected a PDF file, got: %s", file)
            raise ValueError(f"Expected a PDF file, got: {file}")

        has_image = False
        has_table = False

        with pymupdf.open(file) as doc:
            for page in doc:
                text = page.get_text("text").strip()
                page_has_images = bool(page.get_images(full=True))
                page_has_tables = len(page.find_tables().tables) > 0

                if page_has_images or len(text) < 50:
                    has_image = True
                if page_has_tables:
                    has_table = True

                if has_image and has_table:
                    logger.info("PDF triage [%s] -> DOCLING_IMAGE_TABLE", file)
                    return PDFTriage.DOCLING_IMAGE_TABLE

        if has_image:
            logger.info("PDF triage [%s] -> DOCLING_IMAGE_ONLY", file)
            return PDFTriage.DOCLING_IMAGE_ONLY
        if has_table:
            logger.info("PDF triage [%s] -> DOCLING_TABLE_ONLY", file)
            return PDFTriage.DOCLING_TABLE_ONLY

        logger.info("PDF triage [%s] -> FAST_CHUNKING", file)
        return PDFTriage.FAST_CHUNKING


    def factory_chunker(
        self,
        document_id: UUID,
        loaded: LoadedFile
    ) -> list[DocumentChunk]:
        """Load file(s) from URL or local path/dir, check file type, triage, and chunk."""
        file_type = self.detect_file_type(loaded.local_path)
        logger.info("Detected file_type='%s' for: %s", file_type, loaded.source)

        if file_type == "pdf":
            triage = self.pdf_triage(loaded.local_path)

            if triage == PDFTriage.DOCLING_IMAGE_TABLE:
                logger.info("Routing '%s' -> docling_image_table", loaded.source)
                selected: BaseChunker = self.docling_image_table
            elif triage == PDFTriage.DOCLING_IMAGE_ONLY:
                logger.info("Routing '%s' -> docling_image_only", loaded.source)
                selected = self.docling_image_only
            elif triage == PDFTriage.DOCLING_TABLE_ONLY:
                logger.info("Routing '%s' -> docling_table_only", loaded.source)
                selected = self.docling_table_only
            else:
                # simple PDF (no image/table): convert PDF -> MD via MDChunker
                logger.info("Routing '%s' -> md_chunker (fast PDF -> MD)", loaded.source)
                selected = self.md_chunker
        elif file_type in MD_EXTENSIONS:
            logger.info("Routing '%s' -> md_chunker", loaded.source)
            selected = self.md_chunker
        elif file_type in TXT_EXTENSIONS:
            logger.info("Routing '%s' -> txt_chunker", loaded.source)
            selected = self.txt_chunker
        elif file_type in CODE_EXTENSIONS:
            logger.info("Routing '%s' -> code_chunker", loaded.source)
            selected = self.code_chunker
        elif file_type in TABULAR_EXTENSIONS:
            logger.info("Routing '%s' -> tabular_chunker", loaded.source)
            selected = self.tabular_chunker
        else:
            logger.warning("Unsupported file type '%s': %s", file_type, loaded.source)
            raise ValueError(f"Unsupported file type '{file_type}': {loaded.source}")

        chunks = selected.chunk(
            document_id=document_id,
            path=loaded.local_path,
            source=loaded.source,
            content_hash=loaded.content_hash,
        )
        logger.info("Produced %d chunk(s) for: %s", len(chunks), loaded.source)
        return chunks
