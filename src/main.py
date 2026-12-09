import logging
from core.settings import settings
logging.basicConfig(level=settings.LOG_LEVEL)

from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI

# import clients
from clients.duckdb_client import close_duckdb_connection, init_duckdb_client
from clients.embedder_client import close_embedder_connection
from clients.openai_client import close_model_connection
from clients.postgres_client import close_postgres_connection, init_postgres_client
from clients.qdrant_client import close_qdrant_connection, init_qdrant_client
from clients.s3_client import close_s3_connection, init_s3_client
from clients.redis_client import init_redis_client, close_redis_connection

from rag.embeddings.document_vector_store import DocumentVectorStore
from rag.retriever.calibration import calibrate_reranker

# import models
from rag.ingestion_pipeline import *

# import routers & MCP server
from mcp_server.server import mcp_http_app
from rag.ingestion_pipeline.router import router as ingestion_router 

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI Lifespan context manager for startup and shutdown hooks."""
    logger.info(
        " Starting up %s (Environment: %s)...",
        settings.APP_NAME,
        settings.ENVIRONMENT,
    )

    try:
        try:
            await init_postgres_client()
            logger.info(" Startup -> Postgres initialized successfully.")

            await init_qdrant_client()
            logger.info(" Startup -> Qdrant initialized successfully.")
            
            # index fields
            store = DocumentVectorStore(vector_name="dense")
            await store.ensure_payload_indexes()
            logger.info(" Startup -> Qdrant fields are indexed successfully.")

            await init_s3_client()
            logger.info(" Startup -> S3 initialized successfully.")

            anchors = await calibrate_reranker()
            if anchors is not None:
                logger.info(
                    " Startup -> Reranker calibrated (neg=%.6f, pos=%.6f).",
                    anchors.neg_anchor,
                    anchors.pos_anchor,
                )
                
            await init_redis_client()
            logger.info(" Startup -> Redis initialized successfully.")

            await init_duckdb_client()
            logger.info(" Startup -> DuckDB initialized successfully.")
        
        except Exception:
            logger.exception("Failed during application startup.")
            raise

        async with mcp_http_app.lifespan(app):
            logger.info(" Startup -> FastMCP server initialized successfully.")
            yield
    finally:
        logger.info(" Shutting down %s clients...", settings.APP_NAME)
        for name, closer in (
            ("S3", close_s3_connection),
            ("Qdrant", close_qdrant_connection),
            ("Postgres", close_postgres_connection),
            ("Embedder", close_embedder_connection),
            ("OpenAI", close_model_connection),
            ("Redis", close_redis_connection),
            ("DuckDB", close_duckdb_connection),
        ):
            try:
                await closer()
                logger.info(" Shutdown -> Clients connection closed successfully.")
            except Exception:
                logger.exception(" Error closing %s client during shutdown.", name)


# Conditionally disable Swagger UI (/docs), ReDoc (/redoc), and OpenAPI schema (/openapi.json) in production
is_prod = settings.ENVIRONMENT == "prod"
docs_url = settings.API_DOCS_URL if is_prod else "/docs"
redoc_url = settings.API_REDOC_URL if is_prod else "/redoc"
openapi_url = settings.OPENAPI_URL if is_prod else "/openapi.json"

app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    docs_url=docs_url,
    redoc_url=redoc_url,
    openapi_url=openapi_url,
    lifespan=lifespan,
)


# mount module routers & MCP server
app.include_router(ingestion_router)
app.mount("/mcp", mcp_http_app)
