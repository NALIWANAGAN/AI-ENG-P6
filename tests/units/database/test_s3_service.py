from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

import clients.s3_client as s3_module
from core.settings import settings
from database.s3_service import S3StorageService


def _client_error(code: str | None = None) -> ClientError:
    error_body: dict[str, object] = (
        {"Error": {"Code": code, "Message": f"Simulated {code}"}}
        if code is not None
        else {}
    )
    return ClientError(error_body, "S3Operation")


@pytest.fixture
def service() -> S3StorageService:
    return S3StorageService()


# =======================================================
# get_file_byte_size
# =======================================================


@pytest.mark.anyio
class TestGetFileByteSize:
    async def test_happy_returns_content_length(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 4096}

        size = await service.get_file_byte_size("docs/report.pdf")

        assert size == 4096
        mock_s3_client.head_object.assert_awaited_once_with(
            Bucket=settings.S3_BUCKET_NAME,
            Key="docs/report.pdf",
        )

    async def test_edge_returns_zero_for_empty_object(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.head_object.return_value = {"ContentLength": 0}

        size = await service.get_file_byte_size("docs/empty.txt")

        assert size == 0

    @pytest.mark.parametrize("error_code", ["404", "NoSuchKey", "NotFound"])
    async def test_edge_returns_none_for_missing_object_error_codes(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        error_code: str,
    ) -> None:
        mock_s3_client.head_object.side_effect = _client_error(error_code)

        size = await service.get_file_byte_size("docs/missing.pdf")

        assert size is None

    @pytest.mark.parametrize("error_code", ["403", "AccessDenied", "500", None])
    async def test_sad_reraises_non_not_found_client_error(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        error_code: str | None,
    ) -> None:
        mock_s3_client.head_object.side_effect = _client_error(error_code)

        with pytest.raises(ClientError):
            await service.get_file_byte_size("docs/forbidden.pdf")

    async def test_sad_propagates_unexpected_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.head_object.side_effect = RuntimeError("S3 timeout")

        with pytest.raises(RuntimeError, match="S3 timeout"):
            await service.get_file_byte_size("docs/report.pdf")

    async def test_sad_raises_when_s3_client_uninitialized(
        self, service: S3StorageService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(s3_module, "_s3_client", None)

        with pytest.raises(AttributeError):
            await service.get_file_byte_size("docs/report.pdf")


# =======================================================
# generate_upload_url & generate_update_url
# =======================================================


@pytest.mark.anyio
class TestGenerateUploadAndUpdateUrl:
    async def test_happy_generate_upload_url_defaults(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/upload-url"
        )

        url = await service.generate_upload_url(
            object_key="docs/new.pdf",
            content_type="application/pdf",
        )

        assert url == "https://s3.example.test/upload-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="put_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/new.pdf",
                "ContentType": "application/pdf",
            },
            ExpiresIn=3600,
            HttpMethod="PUT",
        )

    async def test_happy_generate_upload_url_custom_expiry_and_bucket(
        self,
        service: S3StorageService,
        mock_s3_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "S3_BUCKET_NAME", "custom-rag-bucket")
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/custom-upload"
        )

        url = await service.generate_upload_url(
            object_key="images/chart.png",
            content_type="image/png",
            expires_in=600,
        )

        assert url == "https://s3.example.test/custom-upload"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="put_object",
            Params={
                "Bucket": "custom-rag-bucket",
                "Key": "images/chart.png",
                "ContentType": "image/png",
            },
            ExpiresIn=600,
            HttpMethod="PUT",
        )

    async def test_happy_generate_update_url_uses_put_presigned_url(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/update-url"
        )

        url = await service.generate_update_url(
            object_key="docs/report.pdf",
            content_type="application/pdf",
            expires_in=900,
        )

        assert url == "https://s3.example.test/update-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="put_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/report.pdf",
                "ContentType": "application/pdf",
            },
            ExpiresIn=900,
            HttpMethod="PUT",
        )

    async def test_sad_generate_upload_url_propagates_client_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = _client_error("403")

        with pytest.raises(ClientError):
            await service.generate_upload_url("docs/a.pdf", "application/pdf")


# =======================================================
# generate_download_url
# =======================================================


@pytest.mark.anyio
class TestGenerateDownloadUrl:
    async def test_happy_inline_preview_omits_content_disposition(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/preview-url"
        )

        url = await service.generate_download_url("docs/report.pdf")

        assert url == "https://s3.example.test/preview-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="get_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/report.pdf",
            },
            ExpiresIn=3600,
            HttpMethod="GET",
        )

    async def test_happy_with_download_filename_sets_attachment_disposition(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/download-url"
        )

        url = await service.generate_download_url(
            object_key="docs/abc123.pdf",
            expires_in=120,
            download_filename="Q3 Report.pdf",
        )

        assert url == "https://s3.example.test/download-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="get_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/abc123.pdf",
                "ResponseContentDisposition": 'attachment; filename="Q3 Report.pdf"',
            },
            ExpiresIn=120,
            HttpMethod="GET",
        )

    async def test_edge_empty_download_filename_omits_content_disposition(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        await service.generate_download_url(
            object_key="docs/report.pdf",
            download_filename="",
        )

        call_kwargs = mock_s3_client.generate_presigned_url.await_args.kwargs
        assert "ResponseContentDisposition" not in call_kwargs["Params"]

    async def test_sad_generate_download_url_propagates_client_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = _client_error("500")

        with pytest.raises(ClientError):
            await service.generate_download_url("docs/report.pdf")


# =======================================================
# generate_delete_url
# =======================================================


@pytest.mark.anyio
class TestGenerateDeleteUrl:
    async def test_happy_default_expiration(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/delete-url"
        )

        url = await service.generate_delete_url("docs/old.pdf")

        assert url == "https://s3.example.test/delete-url"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="delete_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/old.pdf",
            },
            ExpiresIn=300,
            HttpMethod="DELETE",
        )

    async def test_happy_custom_expiration(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.return_value = (
            "https://s3.example.test/delete-short"
        )

        url = await service.generate_delete_url("docs/old.pdf", expires_in=90)

        assert url == "https://s3.example.test/delete-short"
        mock_s3_client.generate_presigned_url.assert_awaited_once_with(
            ClientMethod="delete_object",
            Params={
                "Bucket": settings.S3_BUCKET_NAME,
                "Key": "docs/old.pdf",
            },
            ExpiresIn=90,
            HttpMethod="DELETE",
        )

    async def test_sad_generate_delete_url_propagates_client_error(
        self, service: S3StorageService, mock_s3_client: MagicMock
    ) -> None:
        mock_s3_client.generate_presigned_url.side_effect = _client_error("403")

        with pytest.raises(ClientError):
            await service.generate_delete_url("docs/old.pdf")
