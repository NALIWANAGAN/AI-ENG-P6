import re

from pydantic import BaseModel, Field

from mcp_server.context import ToolRequestScope
from mcp_server.guardrails.exceptions import GuardrailError

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class ValidatedVisionParams(BaseModel):
    """Sanitized and scope-verified inputs for image inspection."""

    asset_key: str = Field(description="Validated S3 asset URI (s3://bucket/object_key).")
    object_key: str = Field(description="Extracted S3 object key within the bucket.")
    question: str = Field(description="Cleaned visual inspection prompt.")


class VisionGuardrail:
    """Stateless validator enforcing safe S3 image asset keys and active-chunk scope."""

    def __init__(self, max_question_length: int = 1000):
        if max_question_length < 1:
            raise ValueError("max_question_length must be >= 1.")
        self.max_question_length = max_question_length

    def validate(
        self,
        asset_key: str,
        question: str,
        scope: ToolRequestScope | None = None,
    ) -> ValidatedVisionParams:
        """Validate asset key format, prompt length, and active request asset allowlist."""
        cleaned_key = (asset_key or "").strip()
        if not cleaned_key:
            raise GuardrailError("asset_key must not be empty.")
        if _CONTROL_CHAR_RE.search(cleaned_key):
            raise GuardrailError("asset_key contains invalid control characters.")
        if not cleaned_key.startswith("s3://"):
            raise GuardrailError("asset_key must use the s3:// scheme.")

        remainder = cleaned_key[5:]
        if "/" not in remainder:
            raise GuardrailError("asset_key must follow the format 's3://<bucket>/<object_key>'.")

        bucket, object_key = remainder.split("/", 1)
        if not bucket.strip() or not object_key.strip():
            raise GuardrailError("asset_key must include both a bucket and an object key.")
        if ".." in object_key.split("/"):
            raise GuardrailError("Path traversal segments ('..') are not allowed in asset_key.")

        if scope is not None and cleaned_key not in scope.allowed_asset_keys:
            raise GuardrailError(
                "Requested image asset_key is not part of the active retrieved chunks."
            )

        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise GuardrailError("question must not be empty.")
        if len(cleaned_question) > self.max_question_length:
            raise GuardrailError(
                f"question exceeds maximum allowed length of {self.max_question_length} characters."
            )

        return ValidatedVisionParams(
            asset_key=cleaned_key,
            object_key=object_key,
            question=cleaned_question,
        )
