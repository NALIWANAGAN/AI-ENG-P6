from pathlib import Path
from typing import Any

import pymupdf

from chunckings.base import BaseChunker
from chunckings.md_chunker import MDChunker
from chunckings.pdf_chunker import PDFChunker
from chunckings.schema import DocumentChunk, PDFTriage
from ingestions.loader import FileLoader


class FactoryChunker:
    def __init__(self):
        self.loader = FileLoader()
        # Load the heavy Docling models once so they are reused across ingestions
        self.docling_image_table = PDFChunker(do_ocr=True, do_tbl_structure=True)
        self.docling_image_only = PDFChunker(do_ocr=True, do_tbl_structure=False)
        self.docling_table_only = PDFChunker(do_ocr=False, do_tbl_structure=True)
        self.md_chunker = MDChunker()

    def detect_file_type(self, file: Path | str) -> str:
        """Detect file type from extension."""
        file_path = Path(file)
        suffix = file_path.suffix.lower().lstrip(".")
        return suffix if suffix else "unknown"

    def pdf_triage(self, file: Path | str) -> PDFTriage:
        """Identify tables or images in a PDF to route to the right chunker."""
        if self.detect_file_type(file) != "pdf":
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
                    return PDFTriage.DOCLING_IMAGE_TABLE

        if has_image:
            return PDFTriage.DOCLING_IMAGE_ONLY
        if has_table:
            return PDFTriage.DOCLING_TABLE_ONLY
        return PDFTriage.FAST_CHUNKING

    def factory_chunker(
        self,
        path: Path | str,
        tokenizer: str | Any | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
    ) -> list[DocumentChunk]:
        """Load file(s) from URL or local path/dir, check file type, triage, and chunk."""
        parsers: dict[type[BaseChunker], Any] = {}
        all_chunks: list[DocumentChunk] = []

        with self.loader.load(path) as loaded_files:
            for loaded in loaded_files:
                file_type = self.detect_file_type(loaded.local_path)

                if file_type == "pdf":
                    triage = self.pdf_triage(loaded.local_path)

                    if triage == PDFTriage.DOCLING_IMAGE_TABLE:
                        selected: BaseChunker = self.docling_image_table
                    elif triage == PDFTriage.DOCLING_IMAGE_ONLY:
                        selected = self.docling_image_only
                    elif triage == PDFTriage.DOCLING_TABLE_ONLY:
                        selected = self.docling_table_only
                    else:
                        # simple PDF (no image/table): convert PDF -> MD via MDChunker
                        selected = self.md_chunker
                elif file_type in ("md", "markdown"):
                    selected = self.md_chunker
                else:
                    # TODO: route other file types here
                    raise ValueError(f"Unsupported file type '{file_type}': {loaded.source}")

                node_parser = None
                if tokenizer is not None:
                    chunker_type = type(selected)
                    if chunker_type not in parsers:
                        parsers[chunker_type] = selected.chunker(
                            tokenizer=tokenizer,
                            max_tokens=max_tokens,
                            merge_peers=merge_peers,
                        )
                    node_parser = parsers[chunker_type]

                chunks = selected.chunk(
                    chunker=node_parser,
                    path=loaded.local_path,
                    source=loaded.source,
                )
                all_chunks.extend(chunks)

        return all_chunks
