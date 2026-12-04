import aioboto3
from botocore.client import Config
from core.settings import settings

def get_async_s3_client():
    """Compatible to local s3 (via MinIo) and Supabase cloud or self hosted. 
    Configurable via .env."""
    async_session = aioboto3.Session()
    
    return async_session.client(
        settings.S3_SERVICE_PROTOCOL, # s3
        endpoint_url=settings.S3_ENDPOINT_URL,  # None/omitted for real AWS S3
        aws_access_key_id=(
            settings.S3_ACCESS_KEY.get_secret_value() \
            if settings.S3_ACCESS_KEY else "provide-access-key"
        ),
        aws_secret_access_key=(
            settings.S3_SECRET_KEY.get_secret_value() \
            if settings.S3_SECRET_KEY else "provide-secret-key"
        ),
        region_name=settings.S3_REGION,
        # Path-style addressing is required for MinIO and most local S3 emulators
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
