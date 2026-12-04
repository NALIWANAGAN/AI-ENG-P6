from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Depends
from database.db_session import get_async_db


class IngestionRepository:
    def __init__(self, db: AsyncSession = Depends(get_async_db)):
        self.db = db

    




