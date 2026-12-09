from datetime import date, datetime, time
from decimal import Decimal
import json
import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

import duckdb
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession

from core.settings import settings
from database.s3_service import S3StorageService
from mcp_server.router.single_step.schema import TurnDetail
from rag.chunkings.schema import AssetMetadata
from rag.retrieval_pipeline.repository import RetrieverRepository
from rag.retriever.asset_hydrator import AssetHydrator
from rag.retriever.schema import RetrievedChunk

if TYPE_CHECKING:
    from rag.retriever.document_reranker import DocumentReranker
    from rag.retriever.document_retriever import DocumentRetriever

logger = logging.getLogger(__name__)

_DEFAULT_COLLECTION_NAME = f"{settings.APP_NAME}_prototype"


def _serialize_cell(value: Any) -> Any:
    """Convert non-JSON-native DuckDB cell values into JSON-safe primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    return value


def _parse_qdrant_record(point: Any) -> RetrievedChunk:
    """Convert a Qdrant Record / ScoredPoint into a RetrievedChunk."""
    payload: dict[str, Any] = point.payload or {}

    content = payload.get("content")
    if not content and isinstance(payload.get("_node_content"), str):
        try:
            content = json.loads(payload["_node_content"]).get("text")
        except json.JSONDecodeError:
            content = None
    content = content or payload.get("embed_text") or ""

    raw_asset = payload.get("asset_metadata")
    asset = (
        AssetMetadata.model_validate(raw_asset)
        if isinstance(raw_asset, dict)
        else None
    )

    return RetrievedChunk(
        chunk_id=UUID(str(point.id)),
        document_id=UUID(str(payload["document_id"])) if payload.get("document_id") else None,
        score=float(getattr(point, "score", 0.0) or 0.0),
        chunk_type=payload.get("chunk_type", "text"),
        content=content,
        embed_text=payload.get("embed_text"),
        source=payload.get("source"),
        page=payload.get("page"),
        path=payload.get("path"),
        parent_id=UUID(str(payload["parent_id"])) if payload.get("parent_id") else None,
        prev_id=UUID(str(payload["prev_id"])) if payload.get("prev_id") else None,
        next_id=UUID(str(payload["next_id"])) if payload.get("next_id") else None,
        asset_metadata=asset,
    )


def _turn_redis_key(thread_id: str, turn_id: str) -> str:
    return f"thread:{thread_id}:turn:{turn_id}"


class SingleStepRepository:
    """Database, vector store, and cache access layer for precision read-only tools."""

    def __init__(
        self,
        duckdb_cursor: duckdb.DuckDBPyConnection | None = None,
        qdrant: AsyncQdrantClient | None = None,
        redis: AsyncRedis | None = None,
        db_session: AsyncSession | None = None,
        retriever: "DocumentRetriever | None" = None,
        reranker: "DocumentReranker | None" = None,
        s3_service: S3StorageService | None = None,
        collection_name: str | None = None,
    ):
        self._duckdb_cursor = duckdb_cursor
        self._qdrant = qdrant
        self._redis = redis
        self._db_session = db_session
        self._retriever = retriever
        self._reranker = reranker
        self._s3_service = s3_service
        self._collection_name = (
            collection_name
            or (getattr(retriever, "collection_name", None) if retriever else None)
            or _DEFAULT_COLLECTION_NAME
        )

    # ------------------------------------------------------------------
    # DuckDB
    # ------------------------------------------------------------------

    def execute_duckdb_query(
        self,
        sql: str,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Execute a validated read-only SQL query on the scoped DuckDB cursor."""
        if self._duckdb_cursor is None:
            raise RuntimeError("DuckDB cursor was not provided to SingleStepRepository.")

        relation = self._duckdb_cursor.execute(sql)
        description = relation.description or []
        columns = [col[0] for col in description]
        raw_rows = relation.fetchall()
        rows = [
            {col: _serialize_cell(val) for col, val in zip(columns, row)}
            for row in raw_rows
        ]
        return columns, rows

    # ------------------------------------------------------------------
    # Qdrant / Retrieval / Asset Hydration
    # ------------------------------------------------------------------

    async def get_qdrant_chunks_by_ids(
        self,
        chunk_ids: list[UUID],
    ) -> list[RetrievedChunk]:
        """Batch-fetch chunks from Qdrant by point ID while preserving requested order."""
        if not chunk_ids:
            return []
        if self._qdrant is None:
            raise RuntimeError("Qdrant client was not provided to SingleStepRepository.")

        if not await self._qdrant.collection_exists(self._collection_name):
            logger.warning("Qdrant collection '%s' does not exist.", self._collection_name)
            return []

        records = await self._qdrant.retrieve(
            collection_name=self._collection_name,
            ids=[str(cid) for cid in chunk_ids],
            with_payload=True,
            with_vectors=False,
        )
        by_id: dict[UUID, RetrievedChunk] = {}
        for rec in records:
            chunk = _parse_qdrant_record(rec)
            by_id[chunk.chunk_id] = chunk

        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def hybrid_search_chunks(
        self,
        query: str,
        top_k: int,
        document_ids: list[UUID] | None = None,
        chunk_types: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run Hybrid Search (dense + BM25 + RRF) with oversampling for deduplication."""
        if self._retriever is None:
            raise RuntimeError("DocumentRetriever was not provided to SingleStepRepository.")

        candidate_limit = max(top_k * 3, 15)
        return await self._retriever.retrieve(
            query=query,
            top_k=candidate_limit,
            prefetch_limit=candidate_limit,
            document_ids=document_ids,
            chunk_types=chunk_types,
        )

    async def rerank_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        max_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks using the calibrated DocumentReranker."""
        if not chunks:
            return []
        if self._reranker is None:
            return chunks[:max_k]

        return await self._reranker.rerank(
            query=query,
            documents=chunks,
            max_k=max_k,
        )

    async def hydrate_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Attach presigned S3 image URLs and Postgres DuckDB tabular schemas."""
        if not chunks:
            return []

        retriever_repo = (
            RetrieverRepository(db=self._db_session)
            if self._db_session is not None
            else None
        )
        hydrator = AssetHydrator(
            retriever_repo=retriever_repo,
            s3=self._s3_service,
        )
        return await hydrator.hydrate(chunks)

    # ------------------------------------------------------------------
    # Redis Turn Memory
    # ------------------------------------------------------------------

    async def get_turns_from_redis(
        self,
        thread_id: str,
        turn_ids: list[str],
    ) -> dict[str, TurnDetail]:
        """Batch-fetch thread-scoped previous turns from Async Redis."""
        if not turn_ids:
            return {}
        if self._redis is None:
            raise RuntimeError("Redis client was not provided to SingleStepRepository.")

        keys = [_turn_redis_key(thread_id, tid) for tid in turn_ids]
        raw_values = await self._redis.mget(keys)

        found: dict[str, TurnDetail] = {}
        for tid, raw in zip(turn_ids, raw_values):
            if raw is None:
                continue
            try:
                data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
                if isinstance(data, dict):
                    data.setdefault("turn_id", tid)
                    found[tid] = TurnDetail.model_validate(data)
            except Exception as exc:
                logger.warning(
                    "Skipping malformed Redis turn payload for thread='%s', turn='%s' (%s: %s).",
                    thread_id,
                    tid,
                    type(exc).__name__,
                    exc,
                )
        return found
