from openai import AsyncOpenAI
from core.settings import settings

embedder_model = AsyncOpenAI(
        base_url=settings.EMBEDDING_MODEL_PROVIDER_URL,
        api_key=(
            settings.EMBEDDING_MODEL_API_KEY.get_secret_value()
            if settings.EMBEDDING_MODEL_API_KEY else "no-api-key"
        ),
    )


async def close_embedder_connection() -> None:
    await embedder_model.close()
