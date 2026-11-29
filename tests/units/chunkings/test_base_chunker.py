from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints
from uuid import uuid4

import pytest

from chunckings.base import BaseChunker
from chunckings.schema import DocumentChunk, DocumentMetadata


class ConcreteChunker(BaseChunker):
    """Minimal concrete implementation for testing BaseChunker."""

    def chunk(
        self,
        chunker: Any | None = None,
        path: Path | str | None = None,
        source: str | None = None,
    ) -> list[DocumentChunk]:
        resolved_source = source or self.source or ""
        return [
            DocumentChunk(
                id=uuid4(),
                type="text",
                content="sample",
                embed_text="sample",
                metadata=DocumentMetadata(source=resolved_source[:500]),
            )
        ]

    def chunker(
        self,
        tokenizer: Any | None = None,
        max_tokens: int = 512,
        merge_peers: bool = True,
    ) -> Any:
        return {"tokenizer": tokenizer, "max_tokens": max_tokens, "merge_peers": merge_peers}


# ---------------------------------------------------------------------------
# Abstract Contract (Sad Paths)
# ---------------------------------------------------------------------------


def test_base_chunker_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        BaseChunker()  # type: ignore[abstract]


def test_subclass_missing_chunk_cannot_be_instantiated():
    class MissingChunk(BaseChunker):
        def chunker(self, tokenizer=None, max_tokens=512, merge_peers=True):
            return None

    with pytest.raises(TypeError):
        MissingChunk()  # type: ignore[abstract]


def test_subclass_missing_chunker_cannot_be_instantiated():
    class MissingChunkerMethod(BaseChunker):
        def chunk(self, chunker=None, path=None, source=None):
            return []

    with pytest.raises(TypeError):
        MissingChunkerMethod()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Initialization (Happy Path & Edge Cases)
# ---------------------------------------------------------------------------


def test_init_defaults_to_none():
    c = ConcreteChunker()
    assert c.path is None
    assert c.source is None


def test_init_does_not_check_path_existence(monkeypatch):
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called")

    monkeypatch.setattr(Path, "exists", fail_exists)

    c = ConcreteChunker("nonexistent/folder/doc.pdf")
    assert isinstance(c.path, Path)
    assert c.path == Path("nonexistent/folder/doc.pdf")
    assert c.source == str(Path("nonexistent/folder/doc.pdf"))


def test_init_with_path_object():
    p = Path("docs/file.md")
    c = ConcreteChunker(path=p)
    assert isinstance(c.path, Path)
    assert c.path == p
    assert c.source == str(p)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/files/doc.pdf",
        "http://example.com/files/readme.md",
    ],
)
def test_init_preserves_http_urls_as_str(url):
    c = ConcreteChunker(path=url)
    assert isinstance(c.path, str)
    assert c.path == url
    assert c.source == url


def test_init_explicit_source_overrides_path():
    c = ConcreteChunker(
        path=Path("/tmp/abc123.pdf"),
        source="https://bucket.example.com/original.pdf",
    )
    assert c.path == Path("/tmp/abc123.pdf")
    assert c.source == "https://bucket.example.com/original.pdf"


def test_init_explicit_empty_source_is_preserved():
    c = ConcreteChunker(path=Path("docs/a.md"), source="")
    assert c.source == ""


def test_init_source_without_path():
    c = ConcreteChunker(path=None, source="https://example.com/only-source.pdf")
    assert c.path is None
    assert c.source == "https://example.com/only-source.pdf"


# ---------------------------------------------------------------------------
# Return Type Annotations
# ---------------------------------------------------------------------------


def test_base_chunk_return_type_annotation_matches_concrete_output():
    ret_hint = get_type_hints(BaseChunker.chunk)["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    c = ConcreteChunker("docs/sample.md")
    result = c.chunk()

    assert isinstance(result, list)
    assert len(result) == 1
    assert all(isinstance(item, DocumentChunk) for item in result)
