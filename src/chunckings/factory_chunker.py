from pathlib import Path

import pymupdf
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from chunckings.base import BaseChunker
from chunckings.code_chunker import CodeChunker, EXT_TO_LANG
from chunckings.md_chunker import MDChunker
from chunckings.pdf_chunker import PDFChunker
from chunckings.schema import DocumentChunk, PDFTriage
from chunckings.txt_chunker import TXTChunker
from ingestions.loader import FileLoader


class FactoryChunker:
    def __init__(self, max_tokens: int = 512, merge_peers: bool = True):
        self.loader = FileLoader()
        # Load the heavy Docling models once so they are reused across ingestions
        self.docling_image_table = PDFChunker(
            do_ocr=True,
            do_tbl_structure=True,
            max_tokens=max_tokens,
            merge_peers=merge_peers,
        )
        self.docling_image_only = PDFChunker(
            do_ocr=True,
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
                model_name="sentence_transformers/BAAI/bge-small-en-v1.5", # 512 token
                device="cpu"
            )
        )
        self.code_chunker = CodeChunker()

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

    def factory_chunker(self, path: Path | str) -> list[DocumentChunk]:
        """Load file(s) from URL or local path/dir, check file type, triage, and chunk."""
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
                elif file_type == "txt":
                    selected = self.txt_chunker
                elif "." + file_type in EXT_TO_LANG.keys():
                    selected = self.code_chunker
                else:
                    # TODO: route other file types here
                    raise ValueError(f"Unsupported file type '{file_type}': {loaded.source}")

                chunks = selected.chunk(
                    path=loaded.local_path,
                    source=loaded.source,
                )
                all_chunks.extend(chunks)

        return all_chunks
