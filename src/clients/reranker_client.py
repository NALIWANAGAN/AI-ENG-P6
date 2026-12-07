from litellm import RerankResponse, arerank
from core.settings import settings


async def reranker_client(query: str, documents: list[str], top_k: int = 5) -> RerankResponse :
    return await arerank(
        model=settings.RERANKER_MODEL_MODEL_NAME,
        custom_llm_provider=settings.RERANKER_PROVIDER,
        api_base=settings.RERANKER_MODEL_PROVIDER_URL,
        api_key=(
            settings.RERANKER_MODEL_API_KEY.get_secret_value()
            if settings.RERANKER_MODEL_API_KEY
            else "provide-secret-key"
        ),
        query=query,
        documents=documents,
        top_n=top_k,
        return_documents=False
    )
