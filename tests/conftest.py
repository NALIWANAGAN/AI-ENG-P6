from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest

import clients.embedder_client as embedder_module
import clients.openai_client as openai_module
import clients.postgres_client as postgres_module
import clients.qdrant_client as qdrant_module
import clients.s3_client as s3_module

@pytest.fixture
def anyio_backend():
    """Run @pytest.mark.anyio tests on asyncio only (trio is not installed)."""
    return "asyncio"


@pytest.fixture
def mock_model_client(monkeypatch):
    """Unit test fixture: replaces the module-level AsyncOpenAI client with a mock."""
    mock_client = MagicMock()
    
    # default text completion response
    mock_message = MagicMock()
    mock_message.content = "Send a greeting."
    mock_message.tool_calls = None
    
    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    
    
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    monkeypatch.setattr(openai_module, "model_client", mock_client)
    return mock_client


@pytest.fixture
def mock_embedder_model(monkeypatch):
    """Unit test fixture: replaces the module-level AsyncOpenAI embedder client with a mock."""
    mock_client = MagicMock()

    mock_embedding = MagicMock()
    mock_embedding.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_embedding.index = 0

    mock_response = MagicMock()
    mock_response.data = [mock_embedding]

    mock_client.embeddings.create = AsyncMock(return_value=mock_response)
    mock_client.close = AsyncMock(return_value=None)

    monkeypatch.setattr(embedder_module, "embedder_model", mock_client)
    return mock_client


@pytest.fixture
def mock_qdrant_client(monkeypatch):
    """Unit test fixture: replaces the module-level AsyncQdrantClient singleton with a mock."""
    mock_client = MagicMock()

    mock_collections = MagicMock()
    mock_collections.collections = []

    mock_points = MagicMock()
    mock_points.points = []

    mock_status = MagicMock()
    mock_status.status = "completed"

    mock_client.get_collections = AsyncMock(return_value=mock_collections)
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_collection = AsyncMock(return_value=True)
    mock_client.create_payload_index = AsyncMock(return_value=mock_status)
    mock_client.upsert = AsyncMock(return_value=mock_status)
    mock_client.scroll = AsyncMock(return_value=([], None))
    mock_client.query_points = AsyncMock(return_value=mock_points)
    mock_client.delete = AsyncMock(return_value=mock_status)
    mock_client.close = AsyncMock(return_value=None)

    monkeypatch.setattr(qdrant_module, "_qdrant_client", mock_client)
    return mock_client


@pytest.fixture
def mock_s3_client(monkeypatch):
    """Unit test fixture: replaces the module-level async S3 singleton with an offline mock."""
    mock_body = MagicMock()
    mock_body.read = AsyncMock(return_value=b"")

    mock_client = MagicMock()
    mock_client.head_bucket = AsyncMock(return_value={})
    mock_client.put_object = AsyncMock(return_value={"ETag": '"mock-etag"'})
    mock_client.get_object = AsyncMock(return_value={"Body": mock_body})
    mock_client.head_object = AsyncMock(return_value={"ContentLength": 0})
    mock_client.list_objects_v2 = AsyncMock(
        return_value={"Contents": [], "IsTruncated": False}
    )
    mock_client.delete_object = AsyncMock(return_value={})
    mock_client.generate_presigned_url = AsyncMock(
        return_value="https://s3.example.test/project-storage/test-key"
    )

    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_client)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(s3_module, "_s3_client_ctx", mock_ctx)
    monkeypatch.setattr(s3_module, "_s3_client", mock_client)
    return mock_client


@pytest.fixture
def mock_postgres_client(monkeypatch):
    """Unit test fixture: replaces Postgres engine & session factory with offline mocks."""
    mock_result = MagicMock()
    mock_result.scalar = MagicMock(return_value=1)
    mock_result.scalar_one = MagicMock(return_value=1)
    mock_result.scalar_one_or_none = MagicMock(return_value=None)
    mock_result.fetchall = MagicMock(return_value=[])
    mock_result.fetchone = MagicMock(return_value=None)

    mock_conn = MagicMock()
    mock_conn.execute = AsyncMock(return_value=mock_result)

    mock_conn_ctx = MagicMock()
    mock_conn_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_engine = MagicMock()
    mock_engine.begin = MagicMock(return_value=mock_conn_ctx)
    mock_engine.connect = MagicMock(return_value=mock_conn_ctx)
    mock_engine.dispose = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.execute = AsyncMock(return_value=mock_result)
    mock_session.commit = AsyncMock(return_value=None)
    mock_session.rollback = AsyncMock(return_value=None)
    mock_session.flush = AsyncMock(return_value=None)
    mock_session.close = AsyncMock(return_value=None)
    mock_session.add = MagicMock()
    mock_session.delete = AsyncMock(return_value=None)

    mock_session_ctx = MagicMock()
    mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_session_factory = MagicMock(return_value=mock_session_ctx)

    monkeypatch.setattr(postgres_module, "_engine", mock_engine)
    monkeypatch.setattr(postgres_module, "session_factory", mock_session_factory)
    return SimpleNamespace(
        engine=mock_engine,
        conn=mock_conn,
        session_factory=mock_session_factory,
        session=mock_session,
        result=mock_result,
    )
