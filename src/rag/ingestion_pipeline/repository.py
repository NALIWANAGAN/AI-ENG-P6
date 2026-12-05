from uuid import UUID

from fastapi import Depends
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from rag.ingestion_pipeline.model import Document, IngestedDocument, IngestionStatus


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


    async def create_ingested_document(self, data: dict) -> IngestedDocument:
        ingested = IngestedDocument(
            document_id=data["document_id"],
            collection_name=data["collection_name"],
            content_hash=data["content_hash"],
            chunking_strategy=data.get("chunking_strategy"),
            pdf_triage=data.get("pdf_triage"),
            embedding_model=data.get("embedding_model"),
            chunk_count=data.get("chunk_count"),
            error_message=data.get("error_message"),
            ingested_at=data.get("ingested_at"),
        )
        self.db.add(ingested)
        await self.db.flush()
        return ingested


    async def update_document_status(self, id: UUID, new_status: IngestionStatus) -> bool:
        stmt = (
            update(Document)
            .where(Document.id == id)
            .where(Document.status != new_status)
            .values(status=new_status)
        )

        result = await self.db.execute(stmt)
        return (result.rowcount or 0) > 0
