from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from rag.ingestion_pipeline.model import Document


class IngestionRepository:
    def __init__(self, db: AsyncSession = Depends(get_async_db)):
        self.db = db

    async def create_documents(self, documents: list[dict]) -> list[Document]:
        if not documents:
            return []

        docs_to_create = [
            Document(
                source=document["source"],
                filename=document["filename"],
                file_type=document["file_type"],
                mime_type=document["mime_type"],
                file_size_bytes=document["file_size_bytes"],
                storage_key=document["storage_key"],
            )
            for document in documents
        ]

        self.db.add_all(docs_to_create)
        await self.db.flush()
        return docs_to_create
