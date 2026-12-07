# Architecture & Client Design Decisions

## Core Design Principle: Model-, Infra-, and Environment-Agnostic

This system decouples RAG logic (chunking, embedding, deduplication, retrieval, reranking) from specific vendors. Every external service sits behind a thin boundary in `src/clients/` and reads runtime configuration from `src/core/settings.py`.

- **Model-agnostic:** Swap cloud APIs (OpenRouter, OpenAI, Cohere) and self-hosted servers (Ollama, vLLM, Infinity) without touching pipeline logic.
- **Infra-agnostic:** Move between local Docker emulators (MinIO, local Qdrant, local Postgres), self-hosted stacks (Supabase self-hosted), and managed cloud services (AWS S3, Qdrant Cloud, Supabase Cloud).
- **Environment-agnostic:** Run identical application code across `dev`, `test`, and `prod` by changing environment configuration only.

*(For `.env` variables and provider swap recipes, see [client-configuration.md](./client-configuration.md).)*

---

## Architecture Decisions

| Layer | Choice | Why This Decision |
| --- | --- | --- |
| **LLM / VLM** | OpenAI-compatible API (`openai.AsyncOpenAI`) | De facto standard supported by OpenRouter, OpenAI, Ollama, and vLLM—avoids vendor-specific SDK lock-in. |
| **Dense Embeddings** | Dedicated `AsyncOpenAI` instance | Separated from LLM/VLM so generation and embedding models can use different providers, keys, or local servers independently. |
| **Sparse Keywords (BM25)** | FastEmbed `Qdrant/bm25` + Qdrant `Modifier.IDF` | Stateless client-side tokenization paired with server-side IDF in Qdrant—eliminates maintaining a separate local keyword index file. |
| **Cross-Encoder Reranker** | Cohere-format `/rerank` API via `litellm.arerank` | Unified interface across OpenRouter, Cohere, and self-hosted rerankers (vLLM/Infinity) without writing custom HTTP adapters per provider. |
| **Vector Store** | Qdrant (`AsyncQdrantClient`) | Stores both `dense` and `bm25` vectors in one collection with native server-side Prefetch + weighted RRF and payload filtering; runs identically locally or in Qdrant Cloud. |
| **Relational Metadata** | PostgreSQL (`SQLAlchemy` async + `asyncpg`) | Source of truth for document status, ingestion history, exact SHA-256 hash lookups, S3 image asset registry (`chunk_assets`), and DuckDB schema catalog (`tabular_tables`). |
| **Object Storage** | S3 Protocol (`aioboto3`, `s3v4`) | Universal API for raw uploads and extracted figure crops across local MinIO, Supabase Storage, Cloudflare R2, and AWS S3. |
| **Tabular Analytics** | DuckDB (`tabular_store.duckdb`) | Embedded analytical SQL engine for structured Excel/CSV tables with zero external server setup, linked via `ingestion.tabular_tables`. |

---

## Client Inventory & Lifecycle Patterns

Each client in `src/clients/` uses the lifecycle pattern that fits how its underlying library manages connections:

| Client | Source File | Role | SDK / Protocol | Pattern | Lifecycle & Rationale |
| --- | --- | --- | --- | --- | --- |
| **LLM / VLM** | `src/clients/openai_client.py` | VLM image transcription & LLM completions | `openai.AsyncOpenAI` | **Module-level singleton** | Instantiated on import (`model_client`) to share one async HTTP pool; closed during FastAPI shutdown (`lifespan`). |
| **Embedder** | `src/clients/embedder_client.py` | Dense chunk & query embeddings | `openai.AsyncOpenAI` | **Module-level singleton** | Separate instance (`embedder_model`) so embedding and LLM providers/quotas stay isolated; closed in `lifespan`. |
| **Reranker** | `src/clients/reranker_client.py` | Cross-encoder reranking of hybrid candidates | `litellm.arerank` | **Stateless async function** | No custom singleton needed—LiteLLM maintains its own internal HTTP client pool (`BaseLLMHTTPHandler`). |
| **Qdrant** | `src/clients/qdrant_client.py` | Hybrid search, RRF, vector dedup, payload indexes | `qdrant_client.AsyncQdrantClient` | **Lifespan singleton** | Initialized in `src/main.py` (`init_qdrant_client`) and closed on shutdown; avoids import-time side effects and simplifies test mocking. |
| **PostgreSQL** | `src/clients/postgres_client.py` | Metadata persistence & exact hash dedup | `SQLAlchemy` + `asyncpg` | **Lifespan singleton pool** | Verified with `SELECT 1` at startup (`pool_size=5`, `max_overflow=10`, `pool_pre_ping=True`); per-request sessions come from `src/database/db_session.py`. |
| **S3 Storage** | `src/clients/s3_client.py` | Presigned URLs, file `HEAD`, & image asset uploads | `aioboto3` (`s3v4`, path-style) | **Lifespan singleton** | Enters the `aioboto3` async context once at startup, verifies the bucket with `head_bucket`, and closes cleanly in `lifespan`. |

### Additional In-Process Singletons (Outside `src/clients/`)

| Component | Source File | Pattern | Why |
| --- | --- | --- | --- |
| **BM25 Sparse Model Cache** | `src/rag/embeddings/document_vector_store.py` | **Lazy module cache (`dict`)** | Prevents FastEmbed from reloading `Qdrant/bm25` on every vector-store or retriever instantiation while sharing one encoder for both `embed()` and `query_embed()`. |
| **Factory Chunker** | `src/rag/ingestion_pipeline/service.py` | **Lazy module singleton** | Loads heavy Docling and HuggingFace (`BAAI/bge-small-en-v1.5`) models once per process instead of per ingestion request. |
