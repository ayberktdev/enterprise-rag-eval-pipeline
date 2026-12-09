import uuid

from pydantic import BaseModel, Field

from src.ingestion.loader import Document


class Chunk(BaseModel):
    chunk_id: str
    content: str = Field(..., min_length=1)
    source: str
    page: int | None = None
    chunk_index: int = Field(..., ge=0)


class RecursiveChunker:
    """Splits text recursively (paragraphs -> lines -> sentences -> words) preserving boundaries."""

    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_text(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size - self.chunk_overlap)
            ]

        parts = text.split(sep)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                if len(part) > self.chunk_size and remaining_seps:
                    chunks.extend(self._split_text(part, remaining_seps))
                    current = ""
                else:
                    overlap_prefix = (
                        current[-self.chunk_overlap :] if self.chunk_overlap and current else ""
                    )
                    current = f"{overlap_prefix}{sep}{part}".strip() if overlap_prefix else part

        if current.strip():
            chunks.append(current.strip())

        return [c for c in chunks if c]

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for doc in documents:
            pieces = self._split_text(doc.content, self.DEFAULT_SEPARATORS)
            for idx, piece in enumerate(pieces):
                deterministic_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.source}:{doc.page}:{idx}")
                )
                all_chunks.append(
                    Chunk(
                        chunk_id=deterministic_id,
                        content=piece,
                        source=doc.source,
                        page=doc.page,
                        chunk_index=idx,
                    )
                )
        return all_chunks
