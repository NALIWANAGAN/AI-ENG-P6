Multimodal hybrid agentic RAG 

---

## Table of Contents

**1. [Technologies](#1-technologies)**

**2. [Ingestion Pipeline](#2-ingestion-pipeline)**

**3. [Infrastructure Environment Agnostic](#3-infrastructure-environment-agnostic)**

---

## 1. Technologies
- **Docling**: For image and table parsing. Mainly use for PDF documents.
- **LlamaIndex**: Utilized parent and child node linking.
- **PyMuPDF**: Fast text-parsing
- 
  
---

## 2. Ingestion Pipeline

<img width="3759" height="958" alt="Hybrid Agentic RAG - Chunking Diagram" src="https://github.com/user-attachments/assets/6211f9c9-9f7c-404a-ab73-07f356ffda0c" />

 The ingestion pipeline begins by identifying the file's content type and routing it through the **Chunker Factory**, which selects the appropriate chunker and applies a format-specific parsing and chunking strategy. Before processing, the pipeline generates a content hash and checks it against previously ingested documents stored in PostgreSQL to detect duplicates content. Documents with sufficiently similar hashes are skipped to prevent redundant processing.

### 1. Format-Specific Chunking

Documents that pass the deduplication check are routed to their corresponding chunkers based on their file format:

* **TXT Chunker:** Processes plain-text files and divides their content into manageable text chunks.
* **MD Chunker:** Parses Markdown documents while preserving their structural organization.
* **PDF Chunker:** Uses LiteParse to analyze PDF documents and identify their content structure, including images, tables, and multi-column layouts.
* **XLSX/CSV Chunker:** Processes spreadsheet files and extracts structured tabular data.
* **Code Chunker:** Handles source code files using a format-appropriate chunking strategy.

### 2. PDF Analysis and Multimodal Extraction

PDF documents undergo an initial structural analysis using **LiteParse** to determine whether they contain non-text elements such as images or tables. Documents containing only extractable text can proceed through the regular text-processing path. However, PDFs containing images or tables are routed through the OCR-powered **Docling** pipeline.

Docling is configured with `do_ocr`, `do_table_structure`, and `generate_picture_images` to handle scanned content, reconstruct table structures, and extract embedded pictures. This allows the pipeline to retain information that would otherwise be lost through conventional text extraction.

### 3. Image and Table Processing

Extracted images are stored in the designated storage bucket, with their associated UUIDs and metadata maintained for asset identification and retrieval. Each image asset maintains a foreign key relationship to its corresponding chunked document, allowing the system to trace an extracted asset back to its source document.

Extracted images and tables are subsequently processed by a **Vision-Language Model (VLM)**, which generates textual transcriptions describing their visual and contextual information. These transcriptions convert otherwise non-embeddable visual content into meaningful textual representations that can participate in semantic retrieval.

### 4. Text Consolidation and Document Chunk Assembly

The textual outputs from the format-specific chunkers are consolidated with the transcriptions generated from extracted images and tables. This produces a unified textual representation of the original document, preserving both its native textual content and information derived from non-text elements.

The consolidated content is then organized into document chunks. Each chunk retains its association with the source document and relevant metadata, while extracted image assets maintain their respective relationships with the chunked documents.

### 5. Semantic Near-Duplicate Check

Chunk embeddings are queried against Vector store and scored using weighted similarity (80% vector cosine, 15% filename, 5% uploader). Documents scoring below 80% proceed to indexing; those at or above 80% are flagged as near-duplicates and skipped.

### 6. Metadata Persistence and Vector Embedding

Document and asset metadata are persisted in **PostgreSQL**, maintaining the relationships between source documents, generated chunks, and extracted assets. This provides a structured reference for document management, traceability, and subsequent retrieval operations.

Finally, the generated document chunks are passed to the configured **Text Embedding Model**, which transforms each chunk into a numerical vector representation. These embeddings are stored in the **Vector Database**, enabling semantic similarity search and retrieval during subsequent RAG operations.

### Read the Full Documentation
- **[Chunking Pipeline](docs/pipeline/chunking-pipeline.md)**
- **[Embedding Pipeline](docs/pipeline//embedding-pipeline.md)**

---

## 3. Infrastructure Environment Agnostic
  
---

## Contributing & Connect

This project is **open source** and **open for contributions**—feel free to open an issue or submit a pull request.

- **Email:** [benjicanones6@gmail.com](mailto:benjicanones6@gmail.com)
- **LinkedIn:** [linkedin.com/in/benji-cañones](https://www.linkedin.com/in/benji-cañones)

---
