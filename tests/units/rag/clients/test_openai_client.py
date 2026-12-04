import importlib
from unittest.mock import MagicMock

import pytest
from openai import AsyncOpenAI, OpenAIError
from pydantic import SecretStr

import rag.clients.openai_client as openai_module
from core.settings import settings


# =======================================================
# Fixture-Backed OpenAI Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedOpenAIClient:
    async def test_happy_fixture_replaces_module_client(self, mock_model_client: MagicMock) -> None:
        assert openai_module.model_client is mock_model_client

    async def test_happy_default_text_completion(self, mock_model_client: MagicMock) -> None:
        messages = [{"role": "user", "content": "Hello"}]

        response = await openai_module.model_client.chat.completions.create(
            model=settings.VLM_MODEL_NAME,
            messages=messages,
        )

        message = response.choices[0].message
        assert message.content == "Send a greeting."
        assert message.tool_calls is None
        mock_model_client.chat.completions.create.assert_awaited_once_with(
            model=settings.VLM_MODEL_NAME,
            messages=messages,
        )


    async def test_sad_completion_raises_openai_error(self, mock_model_client: MagicMock) -> None:
        mock_model_client.chat.completions.create.side_effect = OpenAIError("Provider unavailable")

        with pytest.raises(OpenAIError, match="Provider unavailable"):
            await openai_module.model_client.chat.completions.create(
                model=settings.VLM_MODEL_NAME,
                messages=[{"role": "user", "content": "Trigger failure"}],
            )


# =======================================================
# Client Initialization & Settings Tests
# =======================================================


@pytest.mark.anyio
class TestOpenAIClientConfig:
    async def test_happy_initializes_with_configured_url_and_secret_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://example.test/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("test-secret-key"))

        reloaded = None
        try:
            reloaded = importlib.reload(openai_module)
            assert isinstance(reloaded.model_client, AsyncOpenAI)
            assert str(reloaded.model_client.base_url).rstrip("/") == "https://example.test/v1"
            assert reloaded.model_client.api_key == "test-secret-key"
        finally:
            if reloaded is not None:
                await reloaded.model_client.close()
            monkeypatch.undo()
            importlib.reload(openai_module)

    async def test_edge_falls_back_to_placeholder_key_when_api_key_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_API_KEY", None)

        reloaded = None
        try:
            reloaded = importlib.reload(openai_module)
            assert isinstance(reloaded.model_client, AsyncOpenAI)
            assert reloaded.model_client.api_key == "no-api-key"
        finally:
            if reloaded is not None:
                await reloaded.model_client.close()
            monkeypatch.undo()
            importlib.reload(openai_module)