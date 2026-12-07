# Embedding Pipeline

The embedding pipeline turns chunked documents into searchable **dense** (semantic) and **sparse** (BM25 keyword) representations, filters out near-duplicate content before indexing, and stores hybrid vectors alongside structural and asset metadata in Qdrant.

```mermaid
flowchart LR
    C["Document Chunks"] --> D["1. Dense Embedding\n(Batched + Concurrent)"]
    D --> G["2. Near-Duplicate Gate\n(Sampled Cosine + Filename)"]
    G -- "Score >= 80%" --> S["Skip Upsert\n(Flag Duplicate)"]
    G -- "Score < 80%" --> B["3. BM25 Sparse Encoding\n(Path + Content Only)"]
    B --> I["4. Hybrid Qdrant Upsert\n(dense + bm25 + Links)"]
```

---

## 1. Dense Vector Generation

**Source:** `src/rag/embeddings/document_embedder.py`, `src/rag/embeddings/schema.py`

Before calling the embedding model, each `DocumentChunk` is filtered and prepared so only meaningful text is embedded:

- **Embeddable Text Selection:** Uses `embed_text` first (which includes section headings, table profiles, or VLM image descriptions) and falls back to raw `content`. Chunks with empty or whitespace-only text are skipped.
- **Batched Concurrent Processing:** Valid chunks are grouped into batches (`batch_size=32`) and sent concurrently with a bounded limit (`max_concurrency=5`) to balance throughput and provider rate limits. Returned vectors are sorted by response `index` so every vector stays aligned with its original chunk.
- **Retry Resilience:** Transient provider errors (`APIConnectionError`, `APITimeoutError`, `RateLimitError`) are retried up to 4 times with exponential backoff. Each surviving chunk and vector pair is packaged as an `EmbeddedChunk`.
- **Shared Query Space:** The same embedder exposes `embed_query()` for the retrieval pipeline, guaranteeing that search queries and stored chunks always share the exact same model and vector space.

---

## 2. Semantic Near-Duplicate Detection

**Source:** `src/rag/embeddings/dedup.py`

Exact SHA-256 hashing catches identical re-uploads before chunking, but misses files that were slightly edited, re-saved, or re-exported (where even a single metadata byte changes the hash).

After dense embeddings are generated—and before S3 image assets or vectors are persisted—Stage 2 checks for near-duplicates against Qdrant's `dense` index:

1. **Even Chunk Sampling:** Up to `8` chunks are sampled evenly across the document (`sample_size=8`) rather than querying every chunk, keeping checks fast on long documents.
2. **Candidate Scoring (100-Point Scale):** Each sampled vector queries Qdrant (`limit=5`, excluding the incoming `document_id`), takes each existing document's best cosine match per sample, and computes a weighted total:

| Signal | Max Weight | How It Is Scored |
| --- | --- | --- |
| **Semantic Content** | `80%` | Average best cosine similarity across sampled chunks × `80` |
| **Filename Similarity** | `15%` | Normalized filename stem similarity ratio × `15` |
| **Uploader Match** | `5%` | Full `5` points when both uploaders are present and match |

3. **Decision Cutoff:** If the top existing candidate reaches **`>= 80.0%`**, the incoming document is flagged as a near-duplicate and skipped before indexing.

---

## 3. BM25 Sparse Encoding and Metadata Hygiene

**Source:** `src/rag/embeddings/document_vector_store.py`

To complement semantic vectors with exact keyword matching, every indexed chunk also receives a **BM25 sparse vector** powered by FastEmbed (`Qdrant/bm25`) and Qdrant's server-side `Modifier.IDF`:

- **Asymmetric Document vs. Query Weighting:** Document chunks are encoded with `model.embed()` (computing BM25 term-frequency saturation adjusted for chunk length), while search queries use `model.query_embed()` (assigning `1.0` per query term so Qdrant multiplies by live collection-wide IDF for exact BM25 scoring). The FastEmbed model is lazily cached once in memory per process.
- **Metadata Hygiene for BM25:** By default, indexing all metadata into BM25 pollutes term frequencies with UUIDs, S3 URLs, SHA-256 hashes, bounding boxes, and duplicated text. Only the chunk's section `path` and main text are exposed to BM25 encoding; non-lexical fields (`source`, `page`, `parent_id`, `prev_id`, `next_id`, `content_hash`, `chunk_type`, `embed_text`, `document_id`, `asset_metadata`) are explicitly excluded.

---

## 4. Hybrid Vector Indexing and Relationship Mapping

**Source:** `src/rag/embeddings/document_vector_store.py`

Chunks that pass deduplication are converted into Qdrant points storing both vector spaces and full structural provenance:

- **Dual Named Vectors:** Each point stores both `"dense"` (cosine similarity) and `"bm25"` (sparse with `Modifier.IDF`) under one collection, enabling single-request hybrid retrieval.
- **Document & Neighbor Links:** Preserves `SOURCE` (`document_id` / `ref_doc_id`), `PARENT` (e.g., Level-0 table schema chunk), and `PREVIOUS` / `NEXT` sibling links for context expansion during retrieval.
- **Asset References:** Serializes `asset_metadata` (`bbox`, `asset_id`, `asset_key`) directly in the payload so retrieved figures resolve to S3 URIs and retrieved tables resolve to DuckDB table names.
- **Payload Indexes & Retries:** Maintains Qdrant payload indexes on `document_id` (`UUID`), `chunk_type` (`KEYWORD`), and `content_hash` (`KEYWORD`) for fast filtered search and lookups, with up to 4 exponential-backoff retries on transient upsert failures.
