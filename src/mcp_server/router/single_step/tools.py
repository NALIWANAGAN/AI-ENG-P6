from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from mcp_server.router.single_step.schema import DuckDBQueryResponse
from mcp_server.router.single_step.service import SingleStepService

single_step_mcp = FastMCP("single-step-tools")


@single_step_mcp.tool(
    version="0.1",
    title="Run Read-Only DuckDB SQL",
    name="run_duckdb_sql",
    description=(
        "Execute a read-only SELECT or WITH SQL query against ingested Excel/CSV "
        "DuckDB tables for exact aggregations, filtering, joins, and calculations."
    ),
    output_schema=DuckDBQueryResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def run_duckdb_sql_tool(
    sql: Annotated[
        str,
        Field(
            description=(
                "Read-only DuckDB SELECT or WITH query using exact ingested table "
                "and column names."
            )
        ),
    ],
    service: SingleStepService = Depends(SingleStepService),
) -> DuckDBQueryResponse:
    return await service.run_duckdb_sql(sql)
