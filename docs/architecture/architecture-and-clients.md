# Infrastructure Decisions & Client Configuration

## Core Design Principle: Model-, Infra-, and Environment-Agnostic

This project separates business logic (ingestion, chunking, embedding, retrieval) from external providers. Every external dependency sits behind a thin client wrapper in `src/clients/` and reads its configuration exclusively from `src/core/settings.py` (`.env` / OS environment variables).

**Why this matters:**
- **Model-agnostic:** Swap cloud models (OpenRouter, OpenAI, Anthropic-compatible gateways) and local models (Ollama, vLLM, LM Studio) without changing Python code.
- **Infra-agnostic:** Move seamlessly between local emulators (MinIO, local Qdrant), self-hosted stacks (Supabase self-hosted), and managed cloud services (AWS S3, Supabase Cloud, Qdrant Cloud).
- **Environment-agnostic:** Run identical code across `dev`, `test`, and `prod` by changing environment variables only.

---

## Architecture Decisions

| Layer | Technology Choice | Why |
| --- | --- | --- |
| **LLM / VLM** | OpenAI-compatible SDK (`openai.AsyncOpenAI`) | De facto standard API supported by OpenRouter, OpenAI, Ollama, vLLM, and LiteLLM. Avoids provider-specific SDK lock-in. |
| **Embeddings** | Separate `AsyncOpenAI` instance | Decoupled from the LLM/VLM client so chat and embedding models can use different providers, API keys, or local servers independently. |
| **Vector Database** | Qdrant (`qdrant_client.AsyncQdrantClient`) | Open-source, runs identically locally (Docker), self-hosted, or on Qdrant Cloud using the exact same endpoint + API key contract. |
| **Object / Bucket Storage** | S3 Protocol (`aioboto3` with `s3v4` + path-style) | Universal object-storage API compatible with local MinIO, Supabase Storage (local & cloud), Cloudflare R2, and AWS S3. |
| **Tabular SQL Store** | DuckDB (`DUCKDB_NAME`) | Embedded analytical SQL engine requiring zero external server setup, configurable by path per environment. |

---

## Client Reference

All clients read from `settings` in `src/core/settings.py`. Changing a model, bucket provider, or environment only requires updating `.env`.

### 1. LLM / VLM Client (`src/clients/openai_client.py`)
Exports a module-level `model_client` (`AsyncOpenAI`) used for multimodal image description and LLM completions.

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible base URL |
| `LLM_API_KEY` | `None` (falls back to `"no-api-key"`) | Provider API key |
| `VLM_MODEL_NAME` | `nvidia/nemotron-3.5-super-vl:free` | Default multimodal/VLM model ID |

**Swap example (OpenRouter → Local Ollama):**
```env
LLM_PROVIDER_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
VLM_MODEL_NAME=qwen2.5vl:7b
```

---

### 2. Embedding Client (`src/clients/embedder_client.py`)
Exports a module-level `embedder_model` (`AsyncOpenAI`) dedicated solely to vector embeddings. Keeping its URL and API key separate from `model_client` allows mixing providers (e.g., cloud VLM + local embeddings).

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL_PROVIDER_URL` | `https://openrouter.ai/api/v1` | Embedding provider base URL |
| `EMBEDDING_MODEL_API_KEY` | `None` (falls back to `"no-api-key"`) | Embedding provider API key |
| `EMBEDDING_MODEL_NAME` | `qwen/qwen3-embedding-8b:free` | Embedding model ID |

**Swap example (OpenRouter → OpenAI / Local Ollama):**
```env
# OpenAI
EMBEDDING_MODEL_PROVIDER_URL=https://api.openai.com/v1
EMBEDDING_MODEL_API_KEY=sk-...
EMBEDDING_MODEL_NAME=text-embedding-3-large

# Local Ollama
EMBEDDING_MODEL_PROVIDER_URL=http://localhost:11434/v1
EMBEDDING_MODEL_API_KEY=ollama
EMBEDDING_MODEL_NAME=nomic-embed-text
```

---

### 3. Qdrant Vector Store Client (`src/clients/qdrant_client.py`)
Manages an async singleton lifecycle via `init_qdrant_client()`, `qdrant_client()`, and `close_qdrant_connection()`.

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `QDRANT_CLUSTER_ENDPOINT` | `None` | Local or cloud Qdrant URL |
| `QDRANT_API_KEY` | `None` (falls back to `"no-api-key"`) | Qdrant API key |

**Swap example (Local Docker ↔ Qdrant Cloud):**
```env
# Local Docker
QDRANT_CLUSTER_ENDPOINT=http://localhost:6333
QDRANT_API_KEY=

# Qdrant Cloud
QDRANT_CLUSTER_ENDPOINT=https://<cluster-id>.cloud.qdrant.io:6333
QDRANT_API_KEY=your-qdrant-cloud-key
```

---

### 4. S3-Compatible Bucket Client (`src/clients/s3.py`)
Exposes `get_async_s3_client()`, an async `aioboto3` client configured with `signature_version="s3v4"` and `addressing_style="path"` so it works out of the box with local emulators and cloud S3-compatible providers.

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `S3_SERVICE_PROTOCOL` | `s3` | Service protocol name |
| `S3_ENDPOINT_URL` | `http://127.0.0` | Custom endpoint URL (MinIO / Supabase / R2; omit or set `None` for native AWS S3) |
| `S3_ACCESS_KEY` | `None` | Access key ID |
| `S3_SECRET_KEY` | `None` | Secret access key |
| `S3_BUCKET_NAME` | `project-storage` | Target bucket name |
| `S3_REGION` | `local` | Bucket region |

**Swap example (Local MinIO ↔ Supabase Storage ↔ AWS S3):**
```env
# Local MinIO
S3_ENDPOINT_URL=http://127.0.0.1:9000
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET_NAME=project-storage
S3_REGION=local

# Supabase Storage (Cloud or Self-Hosted)
S3_ENDPOINT_URL=https://<project-ref>.supabase.co/storage/v1/s3
S3_ACCESS_KEY=<supabase-s3-access-key>
S3_SECRET_KEY=<supabase-s3-secret-key>
S3_BUCKET_NAME=project-storage
S3_REGION=ap-southeast-1

# AWS S3
S3_ENDPOINT_URL=https://s3.us-east-1.amazonaws.com
S3_ACCESS_KEY=<aws-access-key>
S3_SECRET_KEY=<aws-secret-key>
S3_BUCKET_NAME=my-prod-bucket
S3_REGION=us-east-1
```

---

## Switching Environments

Runtime behavior across `dev`, `test`, and `prod` is controlled through top-level environment variables in `src/core/settings.py`:

| Env Variable | Values / Default | Purpose |
| --- | --- | --- |
| `ENVIRONMENT` | `dev` \| `prod` \| `test` (default: `dev`) | Active runtime profile |
| `RUNNING_LOCALLY` | `true` \| `false` (default: `false`) | Local execution toggle |
| `DEBUG` | `true` \| `false` (default: `true`) | Debug mode flag |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `DUCKDB_NAME` | `tabular_store.duckdb` | DuckDB file path for tabular storage |

No code modifications are needed to promote between environments — supply the appropriate `.env` file or CI/CD environment variables.
