from pathlib import Path

from pydantic import BaseModel, Field
from pypdf import PdfReader


class Document(BaseModel):
    content: str = Field(..., min_length=1)
    source: str
    page: int | None = None


def load_markdown(file_path: Path) -> list[Document]:
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [Document(content=text, source=file_path.name, page=None)]


def load_pdf(file_path: Path) -> list[Document]:
    reader = PdfReader(str(file_path))
    documents: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            documents.append(Document(content=text, source=file_path.name, page=page_num))
    return documents


def load_documents(path: Path) -> list[Document]:
    """Uploads all .pdf and .md files in a single file or folder"""
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    files = [path] if path.is_file() else sorted(path.rglob("*"))
    documents: list[Document] = []

    for file_path in files:
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix in {".md", ".markdown"}:
            documents.extend(load_markdown(file_path))
        elif suffix == ".pdf":
            documents.extend(load_pdf(file_path))

    return documents
