# Chunking Pipeline

The chunking pipeline converts heterogeneous documents (PDFs, spreadsheets, Markdown, plain text, and source code) into semantically coherent, richly linked chunks. Rather than applying a single fixed-window text splitter to every file, it triages each document and routes it to a format-aware chunker that preserves layout, section hierarchy, tables, figures, and relational structure.

```mermaid
flowchart LR
    F["Loaded File"] --> R{"1. Factory Routing\n& PDF Triage"}
    R -- "PDF w/ Images, Tables,\nor Multi-Column" --> PDF["Docling PDF Chunker\n(+ VLM Figures)"]
    R -- "Simple 1-Col PDF / MD" --> MD["Markdown Chunker\n(LiteParse + Headers)"]
    R -- "XLSX / XLSM / CSV / TSV" --> TAB["Schema-Aware Tabular\n(+ FK Joins, DuckDB, VLM)"]
    R -- "TXT / LOG" --> TXT["Semantic Text Chunker"]
    R -- "Code / Config" --> CODE["AST Code Chunker\n(Tree-sitter)"]
    PDF & MD & TAB & TXT & CODE --> OUT["ChunkResult\n(chunks + image_assets + tabular_tables)"]
```

---

## 1. Unified Chunk Contract and Asset Output

**Source:** `src/rag/chunkings/base.py`, `src/rag/chunkings/schema.py`

Every chunker emits a standardized `DocumentChunk` model so downstream embedding, deduplication, and retrieval stay format-agnostic:

- **Dual Text Fields:** Separates `embed_text` (enriched with section headings, captions, or table summaries for better search recall) from raw `content` (clean text, markdown table, or VLM description shown to the LLM).
- **Structural Context & Links:** Tracks `source`, `page` (or sheet index), section hierarchy `path`, file `content_hash`, and doubly-linked graph pointers (`parent_id`, `prev_id`, `next_id`) for neighbor expansion at retrieval time.
- **Asset & Tabular Payloads (`ChunkResult`):** Calling `chunk_with_assets()` returns a `ChunkResult` containing three fields: `chunks`, `image_assets` (`(DocumentChunk, PIL.Image)` pairs), and `tabular_tables` (`TabularTableMeta` descriptors). Keeping storage out of the chunking layer lets the ingestion service handle S3 uploads and PostgreSQL writes atomically only after deduplication passes.

---

## 2. Format Routing and PDF Triage

**Source:** `src/rag/chunkings/factory_chunker.py`, `src/rag/chunkings/schema.py`

`FactoryChunker` detects file type from extension and avoids invoking expensive OCR or layout models when simpler parsers are sufficient:

- **PDF Triage (`PyMuPDF`):** Scans each PDF page for embedded images, sparse/scanned text (`< 50` characters), and tables to classify the document (`DOCLING_IMAGE_TABLE`, `DOCLING_IMAGE_ONLY`, `DOCLING_TABLE_ONLY`, or `FAST_CHUNKING`).
- **Multi-Column Layout Guard:** For text-only PDFs (`FAST_CHUNKING`), a lightweight block-geometry check detects side-by-side body columns. Multi-column PDFs route to `docling_layout_only` (preserving column reading order and section hierarchy), while simple single-column PDFs take the fast `MDChunker` route.
- **Direct Non-PDF Routing:** Markdown (`.md`, `.markdown`), plain text (`.txt`, `.text`, `.log`), spreadsheets (`.xlsx`, `.xlsm`, `.csv`, `.tsv`), and 30+ code/config extensions route directly to their dedicated chunkers. Heavy Docling and HuggingFace models are initialized once and reused across ingestions.

---

## 3. PDF Multimodal Chunking and VLM Image Transcription

**Source:** `src/rag/chunkings/pdf_chunker.py`, `src/rag/chunkings/base.py`

Complex PDFs are parsed with **Docling** using only the pipeline options needed by triage (`do_ocr`, `do_table_structure`, `generate_picture_images`):

- **Layout-Aware Hybrid Chunking:** Docling's `HybridChunker` (`512` max tokens, `cl100k_base`) splits text and tables along document headings and merges short peer paragraphs while preserving table structure, page numbers, bounding boxes, and bucket-safe `asset_id`s.
- **Meaningful Figure Filtering:** When picture extraction is enabled, tiny icons and extreme aspect-ratio artifacts are filtered out (`< 100px` or ratio `> 10:1`).
- **Async VLM Transcription:** Surviving figures are paired with their surrounding section context and caption, encoded as PNGs, and transcribed concurrently via a Vision-Language Model (`describe_image_chunks`, up to 5 concurrent calls). The resulting keyword-dense description becomes searchable text, while the cropped PIL image is returned in `ChunkResult.image_assets` for S3 upload.

---

## 4. Schema-Aware Tabular Chunking (Excel / CSV + DuckDB)

**Source:** `src/rag/chunkings/tabular_chunker.py`, `src/rag/chunkings/base.py`, `src/rag/chunkings/schema.py`

Naive row-slicing destroys spreadsheet context and fails on analytical questions. `TabularChunker` processes workbooks and delimited files in stages:

- **Sheet Cleanup & Island Detection:** Detects uncached Excel formulas (recalculating via LibreOffice when available), unmerges cells, and flood-fills separate content islands on each worksheet—classifying narrative banners, KPI card strips, and structured tables (including 2-row merged headers) independently.
- **Relationship Discovery & Enrichment:** Reads explicit `Schema_Metadata` tabs or infers Primary/Foreign Key links across sheets heuristically (`>= 80%` key overlap). Child table chunks are automatically left-joined with human-readable parent attributes (e.g., customer name, tier, product category) so row chunks remain self-contained during retrieval.
- **Two-Level Hierarchy:** Each table emits a **Level-0 Schema Profile** parent chunk (column ranges, distinct values, FK links, sample rows, and DuckDB reference) followed by **Level-1 child chunks** grouped by entity/period and capped to `512` tokens—with group-level aggregate summaries (sums, averages, category counts) embedded in `embed_text`.
- **Charts, Images & DuckDB Export:** Extracts native Excel chart definitions, transcribes embedded worksheet images via VLM with nearby cell context, and persists clean raw tables into DuckDB (`TabularTableMeta`) so analytical queries can execute exact SQL later.

---

## 5. Text, Markdown, and AST-Aware Code Chunking

**Source:** `src/rag/chunkings/md_chunker.py`, `src/rag/chunkings/txt_chunker.py`, `src/rag/chunkings/code_chunker.py`

| Chunker | Target Formats | Splitting Strategy |
| --- | --- | --- |
| **`MDChunker`** | `.md`, `.markdown`, simple 1-column `.pdf` | Converts PDFs to Markdown via `LiteParse`, splits along Markdown headers, and bounds long sections with a `450`-token / `50`-token overlap window while preserving section `path` and sibling links. |
| **`TXTChunker`** | `.txt`, `.text`, `.log` | Groups topically related sentences using semantic breakpoint detection (`BAAI/bge-small-en-v1.5`) when configured, falling back to regex sentence splitting (`450`-token window) to avoid cutting mid-thought. |
| **`CodeChunker`** | 30+ code & config extensions (`.py`, `.ts`, `.go`, `.sql`, `.yaml`, etc.) | Parses syntax trees with `tree-sitter` (`CodeSplitter`: `40` lines, `15`-line overlap, `1,500`-char cap) so functions and classes stay intact, with a token-splitter fallback for unsupported extensions. |
