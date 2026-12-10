from abc import ABC, abstractmethod
from collections.abc import Sequence

from rag.schemas import DocumentChunk, LoadedSection


class BaseTextSplitter(ABC):
    """Abstract base class for splitting loaded document sections into chunks."""

    @abstractmethod
    def split(self, sections: Sequence[LoadedSection]) -> list[DocumentChunk]:
        """Split extracted document sections into ordered chunks with metadata."""


class RecursiveTextSplitter(BaseTextSplitter):
    """Splits text recursively on structural separators while preserving overlap."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split(self, sections: Sequence[LoadedSection]) -> list[DocumentChunk]:
        """Split each section into overlapping chunks preserving section metadata."""
        chunks: list[DocumentChunk] = []
        chunk_idx = 0
        for section in sections:
            normalized = section.text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not normalized:
                continue
            for piece in self.split_text(normalized):
                metadata = {**section.metadata, "chunk_index": chunk_idx}
                chunks.append(
                    DocumentChunk(
                        chunk_index=chunk_idx,
                        text=piece,
                        metadata=metadata,
                    )
                )
                chunk_idx += 1
        return chunks

    def split_text(self, text: str) -> list[str]:
        """Split a single string into chunks bounded by chunk_size."""
        cleaned = text.strip()
        if not cleaned:
            return []
        return self._recursive_split(cleaned, self.separators)

    def _recursive_split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        separator = ""
        remaining_separators: tuple[str, ...] = ()
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                separator = candidate
                remaining_separators = separators[idx + 1 :]
                break

        if separator == "":
            return self._hard_split(text)

        raw_parts = [part.strip() for part in text.split(separator) if part.strip()]
        fine_parts: list[str] = []
        for part in raw_parts:
            if len(part) <= self.chunk_size:
                fine_parts.append(part)
            elif remaining_separators:
                fine_parts.extend(self._recursive_split(part, remaining_separators))
            else:
                fine_parts.extend(self._hard_split(part))

        return self._merge_parts(fine_parts, joiner=separator if separator != ". " else ". ")

    def _merge_parts(self, parts: list[str], joiner: str) -> list[str]:
        if not parts:
            return []

        merged: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for part in parts:
            part_len = len(part)
            added_len = part_len if not current_parts else len(joiner) + part_len

            if current_parts and current_len + added_len > self.chunk_size:
                merged.append(joiner.join(current_parts))
                current_parts, current_len = self._carry_overlap(current_parts, joiner, part_len)

            current_parts.append(part)
            current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1) * len(
                joiner
            )

        if current_parts:
            merged.append(joiner.join(current_parts))

        return merged

    def _carry_overlap(
        self,
        previous_parts: list[str],
        joiner: str,
        next_part_len: int,
    ) -> tuple[list[str], int]:
        if self.chunk_overlap == 0:
            return [], 0

        overlap_parts: list[str] = []
        overlap_len = 0
        for part in reversed(previous_parts):
            candidate_len = (
                len(part) if not overlap_parts else overlap_len + len(joiner) + len(part)
            )
            if candidate_len > self.chunk_overlap:
                break
            if candidate_len + len(joiner) + next_part_len > self.chunk_size:
                break
            overlap_parts.insert(0, part)
            overlap_len = candidate_len

        return overlap_parts, overlap_len

    def _hard_split(self, text: str) -> list[str]:
        step = max(1, self.chunk_size - self.chunk_overlap)
        chunks: list[str] = []
        for start in range(0, len(text), step):
            slice_text = text[start : start + self.chunk_size].strip()
            if slice_text:
                chunks.append(slice_text)
            if start + self.chunk_size >= len(text):
                break
        return chunks
