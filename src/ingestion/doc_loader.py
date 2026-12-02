"""Load and chunk PDF, DOCX, Markdown, and Text documents with exact citations."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import docx
import pymupdf as fitz
import pymupdf4llm


@dataclass
class DocumentChunk:
    """A single retrievable text chunk with verifiable citation metadata."""

    chunk_id: str
    citation_id: str
    source_type: str  # "pdf" | "docx" | "md" | "txt" | "email" | "slack"
    source_file: str
    location: str  # e.g. "p2" or "s3" or "EM-0001"
    section_title: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text_smart(text: str, chunk_size: int = 900, overlap: int = 180) -> list[str]:
    """Split text along paragraph/sentence boundaries with overlap."""
    text = _clean_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer breaking at double newline, single newline, or sentence end
            window = text[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
            )
            if split_pos > chunk_size // 3:
                end = start + split_pos + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_pdf_chunks(path: Path, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    """Extract PDF pages with exact #p<page> citation tags."""
    chunks: list[DocumentChunk] = []
    doc = fitz.open(path)
    try:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            try:
                page_text = pymupdf4llm.to_markdown(doc, pages=[page_idx]) or ""
            except Exception:
                page_text = ""
            if not page_text.strip():
                page_text = doc[page_idx].get_text("text") or ""
            page_text = _clean_text(page_text)
            if not page_text:
                continue
            pieces = split_text_smart(page_text, chunk_size=chunk_size, overlap=overlap)
            first_line = page_text.splitlines()[0][:80] if page_text else f"Page {page_num}"
            for i, piece in enumerate(pieces, start=1):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.name}::p{page_num}::c{i}",
                        citation_id=f"[DOC: {path.name}#p{page_num}]",
                        source_type="pdf",
                        source_file=path.name,
                        location=f"p{page_num}",
                        section_title=first_line,
                        text=piece,
                    )
                )
    finally:
        doc.close()
    return chunks


def load_docx_chunks(path: Path, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    """Extract DOCX paragraphs and tables grouped by headings."""
    document = docx.Document(path)
    sections: list[tuple[str, list[str]]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    def flush_section() -> None:
        if current_lines:
            sections.append((current_title, list(current_lines)))
            current_lines.clear()

    # Iterate paragraphs and tables in body order
    body = document.element.body
    para_map = {p._element: p for p in document.paragraphs}
    table_map = {t._element: t for t in document.tables}

    for child in body:
        if child in para_map:
            p = para_map[child]
            txt = p.text.strip()
            if not txt:
                continue
            style_name = (p.style.name or "").lower() if p.style else ""
            if "heading" in style_name or "title" in style_name:
                flush_section()
                current_title = txt[:100]
            current_lines.append(txt)
        elif child in table_map:
            t = table_map[child]
            for row in t.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    current_lines.append(" | ".join(cells))

    flush_section()

    chunks: list[DocumentChunk] = []
    for sec_idx, (sec_title, lines) in enumerate(sections, start=1):
        sec_text = "\n".join(lines)
        for i, piece in enumerate(split_text_smart(sec_text, chunk_size, overlap), start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.name}::s{sec_idx}::c{i}",
                    citation_id=f"[DOC: {path.name}#s{sec_idx}]",
                    source_type="docx",
                    source_file=path.name,
                    location=f"s{sec_idx}",
                    section_title=sec_title,
                    text=piece,
                )
            )
    return chunks


def load_text_or_md_chunks(path: Path, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    """Extract Markdown or plain-text files grouped by headings/sections."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower().lstrip(".") or "txt"

    sections: list[tuple[str, str]] = []
    if suffix == "md":
        current_title = "Overview"
        buf: list[str] = []
        for line in raw.splitlines():
            if re.match(r"^#{1,3}\s+", line):
                if buf:
                    sections.append((current_title, "\n".join(buf)))
                    buf.clear()
                current_title = re.sub(r"^#{1,3}\s+", "", line).strip()[:100]
            buf.append(line)
        if buf:
            sections.append((current_title, "\n".join(buf)))
    else:
        sections.append((path.stem, raw))

    chunks: list[DocumentChunk] = []
    for sec_idx, (sec_title, sec_text) in enumerate(sections, start=1):
        for i, piece in enumerate(split_text_smart(sec_text, chunk_size, overlap), start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.name}::s{sec_idx}::c{i}",
                    citation_id=f"[DOC: {path.name}#s{sec_idx}]",
                    source_type=suffix,
                    source_file=path.name,
                    location=f"s{sec_idx}",
                    section_title=sec_title,
                    text=piece,
                )
            )
    return chunks


def load_all_documents(
    doc_dirs: Iterable[Path],
    chunk_size: int = 900,
    overlap: int = 180,
) -> list[DocumentChunk]:
    """Load all supported documents (.pdf, .docx, .md, .txt) from given directories."""
    all_chunks: list[DocumentChunk] = []
    for directory in doc_dirs:
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext == ".pdf":
                all_chunks.extend(load_pdf_chunks(path, chunk_size, overlap))
            elif ext == ".docx":
                all_chunks.extend(load_docx_chunks(path, chunk_size, overlap))
            elif ext in {".md", ".txt"}:
                all_chunks.extend(load_text_or_md_chunks(path, chunk_size, overlap))
    return all_chunks
