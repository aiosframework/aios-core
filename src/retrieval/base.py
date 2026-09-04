from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    score: float


class RetrievalStore(Protocol):
    def search(
        self,
        *,
        vector: Sequence[float],
        owner_subject: str,
        limit: int = 5,
    ) -> list[RetrievedChunk]: ...


class RetrievalValidationError(ValueError):
    pass


class RetrievalStoreError(RuntimeError):
    pass
