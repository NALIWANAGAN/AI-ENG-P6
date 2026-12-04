from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.postgres_base import Base, TimestampMixin, uuid_pk
from rag.chunkings.schema import PDFTriage

INGESTION_SCHEMA = "ingestion"


class IngestionStatus(str, Enum):
    PENDING = "pending"
    CHUNKING = "chunking"
    ENRICHING = "enriching"  # VLM image transcription
    EMBEDDING = "embedding"
    INDEXING = "indexing"    # Qdrant / DuckDB upsert
    COMPLETED = "completed"
    FAILED = "failed"


class AssetType(str, Enum):
    IMAGE = "image"
    CHART = "chart"
    SCANNED_TABLE = "scanned_table"


class Document(TimestampMixin, Base):
    """Ingested document metadata and pipeline provenance (chunks live in Qdrant)."""

    __tablename__ = "documents"
    __table_args__ = (
        Index(
            "ix_documents_active_content_hash",
            "content_hash",
            postgresql_where=text("is_active = true"),
        ),
        Index("ix_documents_collection_status", "collection_name", "status"),
        {"schema": INGESTION_SCHEMA},
    )

    # Canonical document UUID shared with Qdrant payload["document_id"]
    id: Mapped[uuid_pk]

    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)

    # Source & file metadata
    source: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # pdf, md, txt, xlsx, csv, py...
    mime_type: Mapped[str | None] = mapped_column(String(128))
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)  # SHA-256
    storage_key: Mapped[str | None] = mapped_column(String(512), unique=True)  # S3 key for raw document

    # Chunking & embedding provenance (1 row per file — lightweight)
    chunking_strategy: Mapped[str | None] = mapped_column(String(64), index=True)
    pdf_triage: Mapped[PDFTriage | None] = mapped_column(
        SAEnum(
            PDFTriage,
            name="pdf_triage_enum",
            schema=INGESTION_SCHEMA,
            values_callable=lambda e: [m.value for m in e],
        ),
    )
    embedding_model: Mapped[str | None] = mapped_column(String(128))
    chunk_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )

    # Lifecycle, versioning & dedup tracking
    status: Mapped[IngestionStatus] = mapped_column(
        SAEnum(
            IngestionStatus,
            name="ingestion_status_enum",
            schema=INGESTION_SCHEMA,
            values_callable=lambda e: [m.value for m in e],
        ),
        default=IngestionStatus.PENDING,
        nullable=False,
        index=True,
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1, server_default=text("1"), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"), nullable=False)
    duplicate_of_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{INGESTION_SCHEMA}.documents.id", ondelete="SET NULL"),
        index=True,
    )
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Relationships
    assets: Mapped[list["ChunkAsset"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    tabular_tables: Mapped[list["TabularTable"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ChunkAsset(TimestampMixin, Base):
    """Extracted image / chart / scanned table stored in S3, linked to its Document & Qdrant chunk."""

    __tablename__ = "chunk_assets"
    __table_args__ = (
        UniqueConstraint("document_id", "asset_id", name="uq_chunk_assets_doc_asset"),
        {"schema": INGESTION_SCHEMA},
    )

    id: Mapped[uuid_pk]
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{INGESTION_SCHEMA}.documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Soft reference to Qdrant point ID (DocumentChunk.id)
    chunk_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        index=True,
    )

    # Maps directly to AssetMetadata in src/rag/chunkings/schema.py
    asset_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    asset_type: Mapped[AssetType] = mapped_column(
        SAEnum(
            AssetType,
            name="asset_type_enum",
            schema=INGESTION_SCHEMA,
            values_callable=lambda e: [m.value for m in e],
        ),
        default=AssetType.IMAGE,
        nullable=False,
    )
    storage_bucket: Mapped[str] = mapped_column(String(128), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    mime_type: Mapped[str] = mapped_column(String(64), default="image/png", nullable=False)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    page: Mapped[int | None] = mapped_column(Integer)
    bbox: Mapped[list[int] | None] = mapped_column(JSONB)  # PDF [x0,y0,x1,y1] or Excel [min_c,min_r,max_c,max_r]

    # Multimodal VLM transcription provenance
    vlm_description: Mapped[str | None] = mapped_column(Text)  # DocumentChunk.content
    vlm_model: Mapped[str | None] = mapped_column(String(128))

    document: Mapped["Document"] = relationship(back_populates="assets")


class TabularTable(TimestampMixin, Base):
    """Registry linking Excel/CSV Qdrant chunks to persisted DuckDB tables for SQL/Agentic RAG."""

    __tablename__ = "tabular_tables"
    __table_args__ = (
        UniqueConstraint("document_id", "duckdb_table_name", name="uq_tabular_tables_doc_table"),
        {"schema": INGESTION_SCHEMA},
    )

    id: Mapped[uuid_pk]
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{INGESTION_SCHEMA}.documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Optional soft reference to Qdrant schema-summary chunk ID (DocumentChunk.id)
    chunk_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        index=True,
    )

    sheet_name: Mapped[str | None] = mapped_column(String(255))
    table_title: Mapped[str | None] = mapped_column(String(255))
    duckdb_table_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    row_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"), nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"), nullable=False)
    columns_schema: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    relationships_meta: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(back_populates="tabular_tables")
