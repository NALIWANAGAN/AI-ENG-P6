import asyncio
import logging

import duckdb
from fastmcp.dependencies import Depends, Shared

from mcp_server.dependencies import get_sql_guardrail
from mcp_server.exceptions import GuardrailError
from mcp_server.router.single_step.repository import SingleStepRepository
from mcp_server.router.single_step.schema import DuckDBQueryResponse
from mcp_server.router.single_step.sql_guardrail import DuckDBSQLGuardrail

logger = logging.getLogger(__name__)


class SingleStepService:
    """Business logic and guardrail enforcement layer for precision tools."""

    def __init__(
        self,
        repo: SingleStepRepository = Depends(SingleStepRepository),
        sql_guardrail: DuckDBSQLGuardrail = Shared(get_sql_guardrail),
    ):
        self._repo = repo
        self._sql_guardrail = sql_guardrail


    async def run_duckdb_sql(self, sql: str) -> DuckDBQueryResponse:
        """Validate read-only SQL via SQLGlot AST, execute in a worker thread, and return rows."""
        validation = self._sql_guardrail.check_sql(sql)
        if not validation.allowed or not validation.normalized_sql:
            raise GuardrailError(validation.notice)

        safe_sql = validation.normalized_sql

        try:
            columns, rows = await asyncio.to_thread(
                self._repo.execute_duckdb_query, safe_sql
            )
        except duckdb.Error as exc:
            logger.warning(
                "DuckDB SQL execution failed (%s: %s).",
                type(exc).__name__,
                exc,
            )
            raise ValueError(f"DuckDB query failed: {exc}") from exc

        return DuckDBQueryResponse(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=len(rows) >= self._sql_guardrail.max_rows,
            executed_sql=safe_sql,
        )
