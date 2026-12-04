from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession
from clients.postgres_client import session_factory

# FastAPI dependency for async db session
async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    async with session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
