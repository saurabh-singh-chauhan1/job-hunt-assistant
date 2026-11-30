"""Turn resume files (PDF, DOCX, TXT/MD) into plain text."""

from __future__ import annotations

import html
import io
import re
from pathlib import Path


def extract_text(data: bytes, filename: str, min_chars: int = 100) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(parts)
    elif suffix in {".txt", ".md", ""}:
        text = data.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file format: {suffix} (use PDF, DOCX, TXT or MD)")

    text = normalize_whitespace(text)
    if len(text) < min_chars:
        raise ValueError(f"Very little text was extracted from {filename}. If it is a scanned PDF, "
                         "export it as text or DOCX first.")
    return text


def read_resume(path: str | Path) -> str:
    path = Path(path)
    return extract_text(path.read_bytes(), path.name)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t\xa0  ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_text(raw: str) -> str:
    """Job boards return HTML descriptions; reduce them to readable text."""
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n", raw)
    raw = re.sub(r"(?i)<li[^>]*>", "- ", raw)
    raw = re.sub(r"<[^>]+>", "", raw)
    return normalize_whitespace(html.unescape(raw))
