from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import duckdb
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession

from clients.duckdb_client import duckdb_client
import clients.openai_client as openai_client_module
from clients.postgres_client import postgres_session
from clients.qdrant_client import qdrant_client
from clients.redis_client import redis_client
from database.s3_service import S3StorageService
from mcp_server.context import get_request_scope
from mcp_server.schema import ToolRequestScope

if TYPE_CHECKING:
    from mcp_server.router.single_step.memory_guardrail import MemoryGuardrail
    from mcp_server.router.single_step.retrieval_guardrail import RetrievalGuardrail
    from mcp_server.router.single_step.sql_guardrail import DuckDBSQLGuardrail
    from mcp_server.router.single_step.vision_guardrail import VisionGuardrail
    from rag.retriever.document_reranker import DocumentReranker
    from rag.retriever.document_retriever import DocumentRetriever


# ===========================================================================================
# PER-CALL DEPENDENCIES (use with fastmcp.dependencies.Depends)
# ===========================================================================================


@asynccontextmanager
async def get_db_session() -> AsyncIterator[AsyncSession]:
    """Provide a per-call async SQLAlchemy session backed by the shared Postgres pool."""
    factory = postgres_session()
    if factory is None:
        raise RuntimeError(
            "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
        )
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def get_optional_db_session() -> AsyncIterator[AsyncSession | None]:
    """Yield a Postgres session when initialized, or None for offline/non-tabular hydration."""
    factory = postgres_session()
    if factory is None:
        yield None
        return
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def get_duckdb_conn() -> AsyncIterator[duckdb.DuckDBPyConnection]:
    """Provide a per-call read-only DuckDB cursor backed by the shared DuckDB singleton."""
    conn = duckdb_client()
    if conn is None:
        raise RuntimeError(
            "DuckDB client is not initialized. Call init_duckdb_client() first."
        )
    cursor = conn.cursor()
    cursor.execute("BEGIN TRANSACTION READ ONLY")
    try:
        yield cursor
    finally:
        try:
            cursor.execute("ROLLBACK")
        except duckdb.Error:
            pass
        cursor.close()


@asynccontextmanager
async def get_redis_client() -> AsyncIterator[AsyncRedis]:
    """Yield the initialized shared AsyncRedis client without entering its own context manager."""
    client = redis_client()
    if client is None:
        raise RuntimeError(
            "Redis client is not initialized. Call init_redis_client() first."
        )
    yield client


@asynccontextmanager
async def get_qdrant_client() -> AsyncIterator[AsyncQdrantClient]:
    """Yield the initialized shared AsyncQdrantClient without entering its own context manager."""
    client = qdrant_client()
    if client is None:
        raise RuntimeError(
            "Qdrant client is not initialized. Call init_qdrant_client() first."
        )
    yield client


def get_tool_request_scope() -> ToolRequestScope | None:
    """Return the active per-request security/deduplication scope if set."""
    return get_request_scope()


# ===========================================================================================
# APP-SCOPED SINGLETON DEPENDENCIES (use with fastmcp.dependencies.Shared)
# ===========================================================================================


def get_sql_guardrail() -> "DuckDBSQLGuardrail":
    """Shared stateless DuckDB read-only SQL guardrail."""
    from mcp_server.router.single_step.sql_guardrail import DuckDBSQLGuardrail

    return DuckDBSQLGuardrail(max_rows=100, max_query_length=4000)


def get_vision_guardrail() -> "VisionGuardrail":
    """Shared stateless S3 image inspection guardrail."""
    from mcp_server.router.single_step.vision_guardrail import VisionGuardrail

    return VisionGuardrail(max_question_length=1000)


def get_retrieval_guardrail() -> "RetrievalGuardrail":
    """Shared stateless retrieval expansion guardrail."""
    from mcp_server.router.single_step.retrieval_guardrail import RetrievalGuardrail

    return RetrievalGuardrail(max_query_length=500, max_top_k=6)


def get_memory_guardrail() -> "MemoryGuardrail":
    """Shared stateless thread-isolated turn lookup guardrail."""
    from mcp_server.router.single_step.memory_guardrail import MemoryGuardrail

    return MemoryGuardrail(max_turns=3, max_id_length=128)


def get_s3_service() -> S3StorageService:
    """Shared S3 storage helper backed by the initialized aioboto3 client."""
    return S3StorageService()


@asynccontextmanager
async def get_document_retriever() -> AsyncIterator["DocumentRetriever"]:
    """Shared Hybrid DocumentRetriever (avoids reloading FastEmbed BM25 per call)."""
    from rag.retriever.document_retriever import DocumentRetriever

    yield DocumentRetriever()


@asynccontextmanager
async def get_document_reranker() -> AsyncIterator["DocumentReranker"]:
    """Shared Two-Anchor calibrated DocumentReranker."""
    from rag.retriever.document_reranker import DocumentReranker

    yield DocumentReranker()


@asynccontextmanager
async def get_vlm_client() -> AsyncIterator[AsyncOpenAI]:
    """Shared OpenAI-compatible async client used for VLM image inspection."""
    yield openai_client_module.model_client
