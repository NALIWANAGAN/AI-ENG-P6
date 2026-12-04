from unittest.mock import AsyncMock, MagicMock
import pytest

import rag.clients.embedder_client as embedder_module
import rag.clients.openai_client as openai_module
import rag.clients.qdrant_client as qdrant_module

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
