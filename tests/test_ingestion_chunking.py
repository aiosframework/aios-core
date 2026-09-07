import pytest

from src.ingestion.base import IngestionValidationError
from src.ingestion.chunking import (
    DocumentChunk,
    chunk_document,
)


def test_short_document_is_single_normalized_chunk():
    chunks = chunk_document(
        "  safe document  ",
        chunk_size=100,
        chunk_overlap=10,
        max_document_chars=1000,
    )

    assert chunks == (
        DocumentChunk(
            index=0,
            text="safe document",
        ),
    )


def test_chunking_is_deterministic():
    first = chunk_document(
        "abcdefghij",
        chunk_size=4,
        chunk_overlap=1,
        max_document_chars=100,
    )

    second = chunk_document(
        "abcdefghij",
        chunk_size=4,
        chunk_overlap=1,
        max_document_chars=100,
    )

    assert first == second


def test_overlap_and_indexes_are_exact():
    chunks = chunk_document(
        "abcdefghij",
        chunk_size=4,
        chunk_overlap=1,
        max_document_chars=100,
    )

    assert [(chunk.index, chunk.text) for chunk in chunks] == [
        (0, "abcd"),
        (1, "defg"),
        (2, "ghij"),
    ]


def test_no_overlap_is_supported():
    chunks = chunk_document(
        "abcdefgh",
        chunk_size=3,
        chunk_overlap=0,
        max_document_chars=100,
    )

    assert [chunk.text for chunk in chunks] == [
        "abc",
        "def",
        "gh",
    ]


def test_exact_chunk_size_produces_one_chunk():
    chunks = chunk_document(
        "abcd",
        chunk_size=4,
        chunk_overlap=1,
        max_document_chars=100,
    )

    assert len(chunks) == 1
    assert chunks[0].text == "abcd"


def test_document_limit_uses_normalized_text():
    chunks = chunk_document(
        "  abcd  ",
        chunk_size=4,
        chunk_overlap=0,
        max_document_chars=4,
    )

    assert chunks[0].text == "abcd"


@pytest.mark.parametrize(
    "text",
    (
        "",
        "   ",
        None,
        123,
    ),
)
def test_invalid_document_is_rejected(text):
    with pytest.raises(
        IngestionValidationError,
        match="^Ingestion document is invalid\\.$",
    ):
        chunk_document(
            text,
            chunk_size=4,
            chunk_overlap=1,
            max_document_chars=100,
        )


def test_oversized_document_is_rejected():
    with pytest.raises(
        IngestionValidationError,
        match="^Ingestion document is too large\\.$",
    ):
        chunk_document(
            "abcde",
            chunk_size=4,
            chunk_overlap=1,
            max_document_chars=4,
        )


@pytest.mark.parametrize(
    "chunk_size",
    (
        0,
        -1,
        True,
        1.5,
    ),
)
def test_invalid_chunk_size_is_rejected(
    chunk_size,
):
    with pytest.raises(
        IngestionValidationError,
        match="^Ingestion chunk configuration is invalid\\.$",
    ):
        chunk_document(
            "safe",
            chunk_size=chunk_size,
            chunk_overlap=0,
            max_document_chars=100,
        )


@pytest.mark.parametrize(
    "chunk_overlap",
    (
        -1,
        True,
        4,
        5,
    ),
)
def test_invalid_chunk_overlap_is_rejected(
    chunk_overlap,
):
    with pytest.raises(
        IngestionValidationError,
        match="^Ingestion chunk configuration is invalid\\.$",
    ):
        chunk_document(
            "safe",
            chunk_size=4,
            chunk_overlap=chunk_overlap,
            max_document_chars=100,
        )


@pytest.mark.parametrize(
    "max_document_chars",
    (
        0,
        -1,
        True,
        1.5,
    ),
)
def test_invalid_document_limit_is_rejected(
    max_document_chars,
):
    with pytest.raises(
        IngestionValidationError,
        match="^Ingestion document limit is invalid\\.$",
    ):
        chunk_document(
            "safe",
            chunk_size=4,
            chunk_overlap=0,
            max_document_chars=max_document_chars,
        )


def test_chunk_contract_never_exceeds_chunk_size():
    chunks = chunk_document(
        "abcdefghijklmnopqrstuvwxyz",
        chunk_size=7,
        chunk_overlap=2,
        max_document_chars=100,
    )

    assert all(len(chunk.text) <= 7 for chunk in chunks)

    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
