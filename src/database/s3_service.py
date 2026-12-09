from botocore.exceptions import ClientError

from core.settings import settings
from clients.s3_client import s3_client

# store documents and images
class S3StorageService:

    async def upload_bytes(
        self,
        object_key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload raw bytes directly to S3 and return the ``s3://bucket/key`` URI."""
        await s3_client().put_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=object_key,
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{settings.S3_BUCKET_NAME}/{object_key}"


    async def download_bytes(self, object_key: str) -> tuple[bytes, str | None]:
        """Download raw object bytes and optional Content-Type directly from S3."""
        response = await s3_client().get_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=object_key,
        )
        body = await response["Body"].read()
        content_type = response.get("ContentType")
        return body, content_type


    async def get_file_byte_size(self, object_key: str) -> int | None:
        """
        Returns the object's size in bytes using a lightweight HEAD request.
        Returns None if the object does not exist.
        """
        try:
            response = await s3_client().head_object(
                Bucket=settings.S3_BUCKET_NAME,
                Key=object_key
            )
            return response["ContentLength"]
        except ClientError as ce:
            error_code = ce.response.get("Error", {}).get("Code")
            if error_code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
    
    
    async def generate_upload_url(
        self,
        object_key: str,
        content_type: str,
        expires_in: int = 3600,
    ) -> str:
        """
        Generates a presigned PUT URL for creating OR updating/overwriting a file.
        """
        return await s3_client().generate_presigned_url(
            ClientMethod="put_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": object_key,
                "ContentType": content_type
            },
            ExpiresIn=expires_in,
            HttpMethod="PUT"
        )
        
        
    async def generate_update_url(
        self,
        object_key: str,
        content_type: str,
        expires_in: int = 3600,
    ) -> str:
        """
        In S3, updating/replacing an object is identical to uploading to the same key.
        """
        return await self.generate_upload_url(
            object_key=object_key,
            content_type=content_type,
            expires_in=expires_in,
        )
    
    
    async def generate_download_url(
        self,
        object_key: str,
        expires_in: int = 3600,
        download_filename: str | None = None,
    ) -> str:
        """
        Generates a presigned GET URL for viewing or downloading a file.
        Pass `download_filename` to force the browser to download instead of previewing inline.
        """
        params = {
            "Bucket": settings.S3_BUCKET_NAME,
            "Key": object_key
        }
        
        if download_filename:
            params["ResponseContentDisposition"] = (
                f'attachment; filename="{download_filename}"'
            )
            
        return await s3_client().generate_presigned_url(
            ClientMethod="get_object",
            Params=params,
            ExpiresIn=expires_in,
            HttpMethod="GET",
        )
        
        
    async def generate_delete_url(
        self,
        object_key: str,
        expires_in: int = 300,
    ) -> str:
        """
        Generates a presigned DELETE URL so the client can delete the object directly.
        """
        return await s3_client().generate_presigned_url(
                ClientMethod="delete_object",
                Params={
                    "Bucket": settings.S3_BUCKET_NAME,
                    "Key": object_key,
                },
                ExpiresIn=expires_in,
                HttpMethod="DELETE",
            )
