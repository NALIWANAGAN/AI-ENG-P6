import importlib
from unittest.mock import MagicMock

import pytest
from openai import AsyncOpenAI, OpenAIError
from pydantic import SecretStr

import rag.clients.embedder_client as embedder_module
from core.settings import settings


# =======================================================
# Fixture-Backed Embedder Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedEmbedderClient:
    async def test_happy_fixture_replaces_module_embedder(
        self, mock_embedder_model: MagicMock
    ) -> None:
        assert embedder_module.embedder_model is mock_embedder_model

    async def test_happy_default_embedding_creation(
        self, mock_embedder_model: MagicMock
    ) -> None:
        response = await embedder_module.embedder_model.embeddings.create(
            model=settings.EMBEDDING_MODEL_NAME,
            input="Hybrid RAG chunk text",
        )

        item = response.data[0]
        assert item.index == 0
        assert item.embedding == [0.1, 0.2, 0.3, 0.4]
        mock_embedder_model.embeddings.create.assert_awaited_once_with(
            model=settings.EMBEDDING_MODEL_NAME,
            input="Hybrid RAG chunk text",
        )

    async def test_happy_batch_embedding_override(
        self, mock_embedder_model: MagicMock
    ) -> None:
        first = MagicMock(index=0, embedding=[1.0, 0.0])
        second = MagicMock(index=1, embedding=[0.0, 1.0])
        batch_response = MagicMock(data=[first, second])
        mock_embedder_model.embeddings.create.return_value = batch_response

        inputs = ["first chunk", "second chunk"]
        response = await embedder_module.embedder_model.embeddings.create(
            model=settings.EMBEDDING_MODEL_NAME,
            input=inputs,
        )

        assert [d.embedding for d in response.data] == [[1.0, 0.0], [0.0, 1.0]]
        mock_embedder_model.embeddings.create.assert_awaited_once_with(
            model=settings.EMBEDDING_MODEL_NAME,
            input=inputs,
        )

    async def test_sad_embedding_raises_openai_error(
        self, mock_embedder_model: MagicMock
    ) -> None:
        mock_embedder_model.embeddings.create.side_effect = OpenAIError(
            "Embedding provider unavailable"
        )

        with pytest.raises(OpenAIError, match="Embedding provider unavailable"):
            await embedder_module.embedder_model.embeddings.create(
                model=settings.EMBEDDING_MODEL_NAME,
                input="Trigger failure",
            )


# =======================================================
# Embedder Client Initialization & Settings Tests
# =======================================================


@pytest.mark.anyio
class TestEmbedderClientConfig:
    async def test_happy_initializes_with_configured_url_and_secret_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_PROVIDER_URL", "https://embed.example.test/v1"
        )
        monkeypatch.setattr(
            settings, "EMBEDDING_MODEL_API_KEY", SecretStr("embed-secret-key")
        )

        reloaded = None
        try:
            reloaded = importlib.reload(embedder_module)
            assert isinstance(reloaded.embedder_model, AsyncOpenAI)
            assert (
                str(reloaded.embedder_model.base_url).rstrip("/")
                == "https://embed.example.test/v1"
            )
            assert reloaded.embedder_model.api_key == "embed-secret-key"
        finally:
            if reloaded is not None:
                await reloaded.embedder_model.close()
            monkeypatch.undo()
            importlib.reload(embedder_module)

    async def test_edge_falls_back_to_placeholder_key_when_api_key_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "EMBEDDING_MODEL_API_KEY", None)

        reloaded = None
        try:
            reloaded = importlib.reload(embedder_module)
            assert isinstance(reloaded.embedder_model, AsyncOpenAI)
            assert reloaded.embedder_model.api_key == "no-api-key"
        finally:
            if reloaded is not None:
                await reloaded.embedder_model.close()
            monkeypatch.undo()
            importlib.reload(embedder_module)

    async def test_edge_does_not_leak_llm_api_key_into_embedder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("llm-only-secret"))
        monkeypatch.setattr(settings, "EMBEDDING_MODEL_API_KEY", None)

        reloaded = None
        try:
            reloaded = importlib.reload(embedder_module)
            assert isinstance(reloaded.embedder_model, AsyncOpenAI)
            assert reloaded.embedder_model.api_key == "no-api-key"
        finally:
            if reloaded is not None:
                await reloaded.embedder_model.close()
            monkeypatch.undo()
            importlib.reload(embedder_module)
