"""
ingest.py
Parses uploaded files (PDF, DOCX, TXT, MD) into text, then splits into chunks.
"""

import os
import re
from dataclasses import dataclass
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    text: str
    source: str       # filename
    chunk_id: int
    page: int = None  # only meaningful for PDFs


# ---------- File parsers ----------

def parse_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def parse_md(file_path: str) -> str:
    return parse_txt(file_path)


def parse_docx(file_path: str) -> str:
    import docx
    doc = docx.Document(file_path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def parse_pdf(file_path: str) -> List[tuple]:
    """Returns list of (page_number, text) tuples."""
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


def parse_file(file_path: str) -> List[tuple]:
    """
    Returns list of (page_number_or_None, text) for the file.
    For non-PDF files, page is None and whole file is one "page".
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return parse_pdf(file_path)
    elif ext == ".docx":
        return [(None, parse_docx(file_path))]
    elif ext in (".txt",):
        return [(None, parse_txt(file_path))]
    elif ext in (".md",):
        return [(None, parse_md(file_path))]
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ---------- Chunking ----------

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
   
    text = clean_text(text)
    if not text:
        return []
    splitter= RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n","\n","."," ",""],
    )
    return splitter.split_text(text)


def build_chunks_from_files(file_paths: List[str]) -> List[Chunk]:
    """
    Main entry point: given a list of file paths, parse + chunk all of them.
    Returns a flat list of Chunk objects.
    """
    all_chunks = []
    chunk_id = 0
    for file_path in file_paths:
        filename = os.path.basename(file_path)
        pages = parse_file(file_path)
        for page_num, page_text in pages:
            pieces = chunk_text(page_text)
            for piece in pieces:
                all_chunks.append(
                    Chunk(text=piece, source=filename, chunk_id=chunk_id, page=page_num)
                )
                chunk_id += 1
    return all_chunks


if __name__ == "__main__":
    # Quick manual test — see bottom of message for how to run this.
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file1> <file2> ...")
        sys.exit(1)

    chunks = build_chunks_from_files(sys.argv[1:])
    print(f"\nTotal chunks created: {len(chunks)}\n")
    for c in chunks[:3]:
        print(f"--- Chunk {c.chunk_id} | source={c.source} | page={c.page} ---")
        print(c.text[:200], "...\n")
