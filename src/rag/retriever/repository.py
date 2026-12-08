from uuid import UUID

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from rag.ingestion_pipeline.model import TabularTable


class RetrieverRepository:
    """Read-only database lookups used to hydrate retrieved chunks."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)):
        self.db = db

    async def get_tabular_tables_by_names(
        self,
        table_names: list[str],
        document_ids: list[UUID] | None = None,
    ) -> list[TabularTable]:
        """Batch-fetch TabularTable metadata rows matching DuckDB table names."""
        if not table_names:
            return []

        stmt = select(TabularTable).where(
            TabularTable.duckdb_table_name.in_(table_names)
        )
        if document_ids:
            stmt = stmt.where(TabularTable.document_id.in_(document_ids))

        result = await self.db.execute(stmt)
        return list(result.scalars().all())
