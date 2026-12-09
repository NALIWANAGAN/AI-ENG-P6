import asyncio
import logging
from pathlib import Path

import duckdb

from core.settings import settings

logger = logging.getLogger(__name__)

_duckdb_conn: duckdb.DuckDBPyConnection | None = None


async def init_duckdb_client() -> None:
    """Initialize and verify the singleton DuckDB connection."""
    global _duckdb_conn

    if _duckdb_conn is not None:
        await close_duckdb_connection()

    db_path = Path(settings.DUCKDB_NAME)
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Initializing DuckDB client (%s)...", db_path)
    conn = await asyncio.to_thread(duckdb.connect, str(db_path))
    _duckdb_conn = conn

    try:
        await asyncio.to_thread(conn.execute, "SELECT 1")
        logger.info("DuckDB client initialized successfully.")
    except Exception as exc:
        logger.error("Failed to initialize DuckDB client: %s", exc)
        await close_duckdb_connection()
        raise


async def close_duckdb_connection() -> None:
    """Close the singleton DuckDB connection."""
    global _duckdb_conn
    conn = _duckdb_conn
    _duckdb_conn = None
    if conn is not None:
        logger.info("Closing DuckDB connection...")
        await asyncio.to_thread(conn.close)
        logger.info("DuckDB connection closed.")


def duckdb_client() -> duckdb.DuckDBPyConnection | None:
    """Return the active singleton DuckDB connection."""
    return _duckdb_conn
