from pathlib import Path

import duckdb
import pytest

import clients.duckdb_client as duckdb_mod
from clients.duckdb_client import (
    close_duckdb_connection,
    duckdb_client,
    init_duckdb_client,
)


@pytest.mark.anyio
class TestMockedDuckDBClient:
    async def test_fixture_replaces_duckdb_singleton(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        assert duckdb_client() is mock_duckdb_client

    async def test_fixture_supports_isolated_queries_and_readonly_cursors(
        self, mock_duckdb_client: duckdb.DuckDBPyConnection
    ) -> None:
        conn = duckdb_client()
        assert conn is not None

        conn.execute("CREATE TABLE sales (region VARCHAR, revenue DOUBLE)")
        conn.execute("INSERT INTO sales VALUES ('APAC', 120.5), ('EMEA', 89.5)")

        cursor = conn.cursor()
        try:
            cursor.execute("BEGIN TRANSACTION READ ONLY")
            assert cursor.execute(
                "SELECT region, revenue FROM sales ORDER BY revenue DESC"
            ).fetchall() == [("APAC", 120.5), ("EMEA", 89.5)]
            with pytest.raises(duckdb.TransactionException):
                cursor.execute("INSERT INTO sales VALUES ('NA', 50.0)")
        finally:
            cursor.execute("ROLLBACK")
            cursor.close()


@pytest.mark.anyio
class TestDuckDBClientLifecycle:
    async def test_init_query_and_close_singleton(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_file = tmp_path / "nested" / "tabular.duckdb"
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(db_file))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)

        await init_duckdb_client()
        try:
            conn = duckdb_client()
            assert conn is not None
            assert db_file.exists()
            assert conn.execute("SELECT 42").fetchone() == (42,)
        finally:
            await close_duckdb_connection()

        assert duckdb_client() is None

    async def test_reinit_closes_previous_connection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_file = tmp_path / "tabular.duckdb"
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(db_file))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)

        await init_duckdb_client()
        first = duckdb_client()
        await init_duckdb_client()
        second = duckdb_client()

        try:
            assert first is not None
            assert second is not None
            assert second is not first
        finally:
            await close_duckdb_connection()

    async def test_init_failure_cleans_up_singleton(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class BrokenConn:
            def __init__(self) -> None:
                self.closed = False

            def execute(self, sql: str):
                raise RuntimeError("corrupt db")

            def close(self) -> None:
                self.closed = True

        broken = BrokenConn()
        monkeypatch.setattr(duckdb_mod.settings, "DUCKDB_NAME", str(tmp_path / "bad.duckdb"))
        monkeypatch.setattr(duckdb_mod, "_duckdb_conn", None)
        monkeypatch.setattr(duckdb_mod.duckdb, "connect", lambda _: broken)

        with pytest.raises(RuntimeError, match="corrupt db"):
            await init_duckdb_client()

        assert broken.closed is True
        assert duckdb_client() is None
