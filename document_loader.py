"""
document_loader.py
-------------------
Handles reading PDF files and splitting their text into overlapping
chunks that are small enough to embed and retrieve accurately.

Each chunk keeps metadata about which document and which page it came
from, so the chatbot can always tell the user exactly where an answer
came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from pypdf import PdfReader

try:
    # Preferred: the standalone, lightweight text-splitters package.
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Fallback for older langchain installs that bundle the splitter.
    from langchain.text_splitter import RecursiveCharacterTextSplitter


@dataclass
class DocChunk:
    """A single chunk of text plus the metadata needed to trace it back
    to its source document and page number."""

    text: str
    source: str
    page: int
    chunk_id: str = field(default="")


def extract_pages_from_pdf(file_path: str, source_name: str | None = None) -> List[dict]:
    """
    Reads every page of a PDF and returns a list of dicts:
        {"text": <page text>, "source": <file name>, "page": <page number>}

    Empty pages (no extractable text) are skipped safely instead of
    raising an error, since some PDFs contain blank or image-only pages.
    """
    source_name = source_name or file_path.split("/")[-1]
    reader = PdfReader(file_path)
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            # Corrupt or unusual page encoding - skip rather than crash
            text = ""

        text = text.strip()
        if not text:
            # Skip empty / scanned pages. OCR could be plugged in here
            # later as an optional extension for scanned documents.
            continue

        pages.append({"text": text, "source": source_name, "page": i})

    return pages


def chunk_pages(
    pages: List[dict],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[DocChunk]:
    """
    Splits each page's text into overlapping chunks using LangChain's
    RecursiveCharacterTextSplitter, which tries to break on paragraph
    and sentence boundaries first so ideas aren't cut mid-thought.

    The suggested beginner settings are chunk_size 700-1000 characters
    and overlap 100-150 characters; the defaults here sit in that range.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[DocChunk] = []
    for page in pages:
        pieces = splitter.split_text(page["text"])
        for j, piece in enumerate(pieces):
            chunk_id = f"{page['source']}::p{page['page']}::c{j}"
            chunks.append(
                DocChunk(
                    text=piece,
                    source=page["source"],
                    page=page["page"],
                    chunk_id=chunk_id,
                )
            )

    return chunks


def process_pdf(
    file_path: str,
    source_name: str | None = None,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[DocChunk]:
    """Convenience wrapper: extract pages from a PDF, then chunk them."""
    pages = extract_pages_from_pdf(file_path, source_name=source_name)
    return chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
