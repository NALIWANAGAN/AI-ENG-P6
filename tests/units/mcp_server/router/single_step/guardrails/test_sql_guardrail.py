import pytest

from mcp_server.exceptions import GuardrailError
from mcp_server.router.single_step.guardrails import DuckDBSQLGuardrail


@pytest.fixture
def guardrail() -> DuckDBSQLGuardrail:
    return DuckDBSQLGuardrail(max_rows=50, max_query_length=500)


class TestDuckDBSQLGuardrail:
    def test_allows_select_and_wraps_with_limit(self, guardrail: DuckDBSQLGuardrail) -> None:
        result = guardrail.validate_and_limit("SELECT region, SUM(revenue) FROM sales GROUP BY region;")
        assert result == "SELECT * FROM (SELECT region, SUM(revenue) FROM sales GROUP BY region) AS _guarded_q LIMIT 50"

    def test_preserves_select_when_existing_limit_within_cap(self, guardrail: DuckDBSQLGuardrail) -> None:
        sql = "SELECT * FROM sales ORDER BY revenue DESC LIMIT 10"
        assert guardrail.validate_and_limit(sql) == sql

    def test_wraps_when_existing_limit_exceeds_cap(self, guardrail: DuckDBSQLGuardrail) -> None:
        sql = "SELECT * FROM sales LIMIT 500"
        result = guardrail.validate_and_limit(sql)
        assert result == "SELECT * FROM (SELECT * FROM sales LIMIT 500) AS _guarded_q LIMIT 50"

    def test_allows_with_cte_query(self, guardrail: DuckDBSQLGuardrail) -> None:
        sql = "WITH totals AS (SELECT dept, SUM(cost) AS c FROM expenses GROUP BY dept) SELECT * FROM totals LIMIT 20"
        assert guardrail.validate_and_limit(sql) == sql

    def test_allows_forbidden_words_inside_string_literals(self, guardrail: DuckDBSQLGuardrail) -> None:
        sql = "SELECT * FROM audit_log WHERE action = 'DELETE' AND note = 'DROP OFF' LIMIT 5"
        assert guardrail.validate_and_limit(sql) == sql

    @pytest.mark.parametrize(
        "bad_sql",
        [
            "",
            "   ",
            ";",
            "DROP TABLE sales",
            "DELETE FROM sales WHERE id = 1",
            "INSERT INTO sales VALUES (1, 2)",
            "UPDATE sales SET revenue = 0",
            "CREATE TABLE evil AS SELECT 1",
            "PRAGMA database_list",
            "COPY sales TO '/tmp/out.csv'",
            "ATTACH '/tmp/other.db' AS other",
            "SELECT * FROM sales; DROP TABLE sales",
            "SELECT * FROM sales -- hidden comment",
            "SELECT /* block comment */ * FROM sales",
            "SELECT * FROM read_csv('/etc/passwd')",
            "SELECT * FROM read_parquet('https://evil.example/a.parquet')",
            "SELECT * FROM glob('*')",
            "WITH x AS (SELECT 1) DELETE FROM sales",
        ],
    )
    def test_rejects_unsafe_or_non_readonly_queries(
        self,
        guardrail: DuckDBSQLGuardrail,
        bad_sql: str,
    ) -> None:
        with pytest.raises(GuardrailError):
            guardrail.validate_and_limit(bad_sql)

    def test_rejects_oversized_query(self, guardrail: DuckDBSQLGuardrail) -> None:
        long_sql = "SELECT " + ", ".join(f"col_{i}" for i in range(200)) + " FROM t"
        with pytest.raises(GuardrailError, match="maximum allowed length"):
            guardrail.validate_and_limit(long_sql)
