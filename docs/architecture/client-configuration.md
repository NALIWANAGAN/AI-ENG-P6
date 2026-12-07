# Client & Environment Configuration

All clients read their configuration from `src/core/settings.py` (loaded from `.env` or OS environment variables). Switching providers or promoting across `dev`, `test`, and `prod` requires no code changes.

*(For architectural rationale and client lifecycle patterns, see [architecture-and-clients.md](./architecture-and-clients.md).)*

---

## 1. LLM / VLM (`src/clients/openai_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible base URL |
| `LLM_API_KEY` | `None` | Provider API key |
| `VLM_MODEL_NAME` | `nvidia/nemotron-3.5-super-vl:free` | Multimodal VLM model ID |

**Swap example (OpenRouter → Local Ollama):**
```env
LLM_PROVIDER_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
VLM_MODEL_NAME=qwen2.5vl:7b
```

---

## 2. Dense Embeddings (`src/clients/embedder_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL_PROVIDER_URL` | `https://openrouter.ai/api/v1` | Embedding provider base URL |
| `EMBEDDING_MODEL_API_KEY` | `None` | Embedding provider API key |
| `EMBEDDING_MODEL_NAME` | `qwen/qwen3-embedding-8b` | Dense embedding model ID |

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

## 3. Reranker (`src/clients/reranker_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `RERANKER_MODEL_PROVIDER_URL` | `https://openrouter.ai/api/v1/rerank` | Cohere-compatible rerank endpoint |
| `RERANKER_PROVIDER` | `cohere` | LiteLLM provider protocol adapter |
| `RERANKER_MODEL_API_KEY` | `None` | Reranker provider API key |
| `RERANKER_MODEL_MODEL_NAME` | `nvidia/nemotron-3.5-rerank-8b:free` | Reranker model ID |

**Swap example (OpenRouter → Cohere Direct / Self-Hosted vLLM):**
```env
# OpenRouter (Cohere Rerank v3.5)
RERANKER_MODEL_PROVIDER_URL=https://openrouter.ai/api/v1/rerank
RERANKER_PROVIDER=cohere
RERANKER_MODEL_API_KEY=sk-or-...
RERANKER_MODEL_MODEL_NAME=cohere/rerank-v3.5

# Cohere Direct
RERANKER_MODEL_PROVIDER_URL=https://api.cohere.ai/v1/rerank
RERANKER_PROVIDER=cohere
RERANKER_MODEL_API_KEY=your-cohere-key
RERANKER_MODEL_MODEL_NAME=rerank-v3.5
```

---

## 4. Qdrant Vector Database (`src/clients/qdrant_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `QDRANT_CLUSTER_ENDPOINT` | `None` | Local or cloud Qdrant URL |
| `QDRANT_API_KEY` | `None` | Qdrant API key (leave empty for unauthenticated local Docker) |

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

## 5. PostgreSQL (`src/clients/postgres_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `None` | Primary Postgres connection string (dev/prod) |
| `TEST_DATABASE_URL` | `None` | Isolated Postgres connection string used when `ENVIRONMENT=test` |

*Note: `settings.async_database_url` automatically normalizes `postgresql://` or `postgres://` to `postgresql+asyncpg://` and strips `?schema=...`.*

---

## 6. S3-Compatible Storage (`src/clients/s3_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `S3_SERVICE_PROTOCOL` | `s3` | Service protocol name |
| `S3_ENDPOINT_URL` | `http://127.0.0.1:9000` | Custom endpoint URL (MinIO / Supabase / R2; leave blank for native AWS S3) |
| `S3_ACCESS_KEY` | `None` | Access key ID |
| `S3_SECRET_KEY` | `None` | Secret access key |
| `S3_BUCKET_NAME` | `project-storage` | Target bucket name |
| `S3_REGION` | `local` | Bucket region |
| `EXPIRES_IN` | `3600` | Presigned URL TTL in seconds |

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
S3_ENDPOINT_URL=
S3_ACCESS_KEY=<aws-access-key>
S3_SECRET_KEY=<aws-secret-key>
S3_BUCKET_NAME=my-prod-bucket
S3_REGION=us-east-1
```

---

## 7. Application & Runtime Flags (`src/core/settings.py`)

| Env Variable | Values / Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `hybrid-agentic-rag` | App title and default Qdrant collection prefix |
| `ENVIRONMENT` | `dev` \| `prod` \| `test` (default: `dev`) | Active runtime profile |
| `DEBUG` | `true` \| `false` (default: `true`) | FastAPI debug mode flag |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `DUCKDB_NAME` | `tabular_store.duckdb` | DuckDB file path for tabular storage |
