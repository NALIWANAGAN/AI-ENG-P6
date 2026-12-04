from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession
from clients.postgres_client import postgres_session


# FastAPI dependency for async db session
async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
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
        finally:
            await session.close()
