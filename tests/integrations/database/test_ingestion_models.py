from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from rag.chunkings.schema import PDFTriage
from rag.ingestion_pipeline.model import (
    AssetType,
    ChunkAsset,
    Document,
    IngestionStatus,
    TabularTable,
)


def _make_document(**overrides) -> Document:
    defaults = {
        "collection_name": "hybrid-agentic-rag_test",
        "source": "https://example.test/sample.pdf",
        "filename": "sample.pdf",
        "file_type": "pdf",
        "content_hash": "a" * 64,
        "chunking_strategy": "pdf_docling_image_table",
        "pdf_triage": PDFTriage.DOCLING_IMAGE_TABLE,
        "status": IngestionStatus.PENDING,
    }
    defaults.update(overrides)
    return Document(**defaults)


@pytest.mark.asyncio
class TestIngestionModelConstraints:
    async def test_document_with_assets_and_tabular_tables_persists_in_transaction(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc = _make_document(storage_key=f"documents/{uuid4()}/sample.pdf")
        mock_postgres_session.add(doc)
        await mock_postgres_session.flush()

        asset = ChunkAsset(
            document_id=doc.id,
            chunk_id=uuid4(),
            asset_id="sample_aaaa_001",
            asset_type=AssetType.IMAGE,
            storage_bucket="project-storage",
            storage_key=f"assets/{doc.id}/sample_aaaa_001.png",
            bbox=[0, 0, 100, 100],
            vlm_description="Architecture diagram",
        )
        table = TabularTable(
            document_id=doc.id,
            chunk_id=uuid4(),
            sheet_name="Summary",
            table_title="Q1 Metrics",
            duckdb_table_name=f"sample__summary__{doc.id.hex[:8]}",
            row_count=10,
            column_count=4,
            columns_schema=[{"name": "metric", "dtype": "varchar"}],
        )
        mock_postgres_session.add_all([asset, table])
        await mock_postgres_session.commit()

        fetched_doc = await mock_postgres_session.get(Document, doc.id)
        assert fetched_doc is not None
        assert fetched_doc.status == IngestionStatus.PENDING
        assert fetched_doc.pdf_triage == PDFTriage.DOCLING_IMAGE_TABLE
        assert fetched_doc.version == 1
        assert fetched_doc.is_active is True

        # Verify FastAPI get_async_db() also shares the same isolated session
        async for dep_session in get_async_db():
            dep_doc = await dep_session.get(Document, doc.id)
            assert dep_doc is not None
            assert dep_doc.id == doc.id

    async def test_unique_storage_key_constraint_enforced(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        shared_key = f"documents/{uuid4()}/duplicate.pdf"
        mock_postgres_session.add(_make_document(storage_key=shared_key))
        await mock_postgres_session.commit()

        mock_postgres_session.add(_make_document(storage_key=shared_key))
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_chunk_asset_composite_unique_constraint(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc1 = _make_document()
        doc2 = _make_document()
        mock_postgres_session.add_all([doc1, doc2])
        await mock_postgres_session.flush()

        # Different documents MAY reuse the same asset_id (re-ingestion / versioning)
        mock_postgres_session.add_all(
            [
                ChunkAsset(
                    document_id=doc1.id,
                    chunk_id=uuid4(),
                    asset_id="report_1234_001",
                    storage_bucket="project-storage",
                    storage_key=f"assets/{doc1.id}/001.png",
                ),
                ChunkAsset(
                    document_id=doc2.id,
                    chunk_id=uuid4(),
                    asset_id="report_1234_001",
                    storage_bucket="project-storage",
                    storage_key=f"assets/{doc2.id}/001.png",
                ),
            ]
        )
        await mock_postgres_session.commit()

        # Same document + same asset_id MUST fail uq_chunk_assets_doc_asset
        mock_postgres_session.add(
            ChunkAsset(
                document_id=doc1.id,
                chunk_id=uuid4(),
                asset_id="report_1234_001",
                storage_bucket="project-storage",
                storage_key=f"assets/{doc1.id}/001_dup.png",
            )
        )
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_foreign_key_constraint_rejects_missing_document(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        orphan_asset = ChunkAsset(
            document_id=uuid4(),
            chunk_id=uuid4(),
            asset_id="orphan_001",
            storage_bucket="project-storage",
            storage_key=f"assets/{uuid4()}/orphan.png",
        )
        mock_postgres_session.add(orphan_asset)
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_delete_document_cascades_children_and_nulls_duplicate_ref(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        original = _make_document()
        mock_postgres_session.add(original)
        await mock_postgres_session.flush()

        duplicate = _make_document(duplicate_of_id=original.id)
        asset = ChunkAsset(
            document_id=original.id,
            chunk_id=uuid4(),
            asset_id="cascade_001",
            storage_bucket="project-storage",
            storage_key=f"assets/{original.id}/cascade.png",
        )
        table = TabularTable(
            document_id=original.id,
            duckdb_table_name=f"cascade_tbl_{original.id.hex[:8]}",
        )
        mock_postgres_session.add_all([duplicate, asset, table])
        await mock_postgres_session.commit()

        await mock_postgres_session.delete(original)
        await mock_postgres_session.commit()

        remaining_assets = (
            await mock_postgres_session.scalars(
                select(ChunkAsset).where(ChunkAsset.id == asset.id)
            )
        ).all()
        remaining_tables = (
            await mock_postgres_session.scalars(
                select(TabularTable).where(TabularTable.id == table.id)
            )
        ).all()
        await mock_postgres_session.refresh(duplicate)

        assert remaining_assets == []
        assert remaining_tables == []
        assert duplicate.duplicate_of_id is None

    async def test_tabular_table_composite_unique_constraint(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        doc = _make_document(file_type="xlsx", filename="metrics.xlsx")
        mock_postgres_session.add(doc)
        await mock_postgres_session.flush()

        table_name = f"metrics__sheet1__{doc.id.hex[:8]}"
        mock_postgres_session.add(
            TabularTable(document_id=doc.id, duckdb_table_name=table_name)
        )
        await mock_postgres_session.commit()

        mock_postgres_session.add(
            TabularTable(document_id=doc.id, duckdb_table_name=table_name)
        )
        with pytest.raises(IntegrityError):
            await mock_postgres_session.commit()
        await mock_postgres_session.rollback()

    async def test_transaction_rollback_leaves_no_persisted_rows(
        self, mock_postgres_session: AsyncSession
    ) -> None:
        # Deterministic storage_key: if a previous run leaked committed rows,
        # this commit would fail uq_documents_storage_key.
        fixed_key = "documents/rollback-isolation-sentinel.pdf"
        mock_postgres_session.add(_make_document(storage_key=fixed_key))
        await mock_postgres_session.commit()

        found = await mock_postgres_session.scalar(
            select(Document).where(Document.storage_key == fixed_key)
        )
        assert found is not None

