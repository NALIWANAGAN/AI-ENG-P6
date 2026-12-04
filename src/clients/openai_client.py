from core.settings import settings
from openai import AsyncOpenAI

model_client = AsyncOpenAI(
    base_url=settings.LLM_PROVIDER_URL,
    api_key=(
        settings.LLM_API_KEY.get_secret_value()
        if settings.LLM_API_KEY else "no-api-key"
    )
)


async def close_model_connection() -> None:
    await model_client.close()
