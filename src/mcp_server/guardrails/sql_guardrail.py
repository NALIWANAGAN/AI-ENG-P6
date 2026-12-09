import re

from mcp_server.guardrails.exceptions import GuardrailError

_COMMENT_RE = re.compile(r"(--|/\*|\*/)")
_SINGLE_QUOTED_STR_RE = re.compile(r"'(?:''|[^'])*'")
_START_READONLY_RE = re.compile(r"^\s*(?:SELECT|WITH)\b", re.IGNORECASE)
_TRAILING_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.IGNORECASE)

_FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "MERGE",
    "COPY",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "EXPORT",
    "IMPORT",
    "LOAD",
    "INSTALL",
    "CALL",
    "EXECUTE",
    "PREPARE",
    "SET",
    "RESET",
    "VACUUM",
    "CHECKPOINT",
    "GRANT",
    "REVOKE",
    "READ_CSV",
    "READ_CSV_AUTO",
    "READ_PARQUET",
    "READ_JSON",
    "READ_JSON_AUTO",
    "READ_TEXT",
    "READ_BLOB",
    "GLOB",
    "HTTPFS",
)
_FORBIDDEN_RE = re.compile(
    r"\b(?:" + "|".join(_FORBIDDEN_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


class DuckDBSQLGuardrail:
    """Stateless validator enforcing strictly read-only, row-capped DuckDB SQL queries."""

    def __init__(self, max_rows: int = 100, max_query_length: int = 4000):
        if max_rows < 1:
            raise ValueError("max_rows must be >= 1.")
        if max_query_length < 1:
            raise ValueError("max_query_length must be >= 1.")
        self.max_rows = max_rows
        self.max_query_length = max_query_length

    def validate_and_limit(self, sql: str) -> str:
        """Validate that `sql` is a single read-only SELECT/WITH query and cap returned rows."""
        if not sql or not sql.strip():
            raise GuardrailError("SQL query must not be empty.")

        cleaned = sql.strip()
        if len(cleaned) > self.max_query_length:
            raise GuardrailError(
                f"SQL query exceeds maximum allowed length of {self.max_query_length} characters."
            )

        if _COMMENT_RE.search(cleaned):
            raise GuardrailError("SQL comments (-- or /* */) are not permitted.")

        # Allow a single optional trailing semicolon, but reject stacked statements.
        if cleaned.endswith(";"):
            cleaned = cleaned[:-1].strip()
        if not cleaned:
            raise GuardrailError("SQL query must not be empty.")
        if ";" in cleaned:
            raise GuardrailError("Multiple SQL statements are not permitted.")

        if not _START_READONLY_RE.match(cleaned):
            raise GuardrailError("Only read-only SELECT or WITH queries are permitted.")

        # Strip single-quoted string literals before keyword scanning so values like 'DELETE' pass.
        sanitized_for_scan = _SINGLE_QUOTED_STR_RE.sub("''", cleaned)
        forbidden_match = _FORBIDDEN_RE.search(sanitized_for_scan)
        if forbidden_match:
            raise GuardrailError(
                f"Forbidden SQL keyword or function detected: '{forbidden_match.group(0).upper()}'."
            )

        limit_match = _TRAILING_LIMIT_RE.search(cleaned)
        if limit_match and int(limit_match.group(1)) <= self.max_rows:
            return cleaned

        return f"SELECT * FROM ({cleaned}) AS _guarded_q LIMIT {self.max_rows}"
