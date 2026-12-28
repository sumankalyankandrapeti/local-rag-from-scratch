from pathlib import Path
from pypdf import PdfReader


def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_markdown_aware(
    text: str,
    source: str,
    max_words: int = 240,
    overlap_words: int = 40,
) -> list[dict]:
    """Splits text by headings first, then wraps long sections with word overlap."""
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for line in text.splitlines():
        if line.startswith("#"):
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = line.lstrip("#").strip() or "Section"
        else:
            buffer.append(line)

    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))

    chunks: list[dict] = []
    chunk_idx = 0

    for heading, body in sections:
        if not body:
            continue
        words = body.split()
        if len(words) <= max_words:
            chunks.append(
                {
                    "id": f"{source}::{chunk_idx}",
                    "source": source,
                    "section": heading,
                    "text": f"Document: {source} | Section: {heading}\n\n{body}",
                }
            )
            chunk_idx += 1
        else:
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                part = " ".join(words[start : start + max_words])
                if not part.strip():
                    continue
                chunks.append(
                    {
                        "id": f"{source}::{chunk_idx}",
                        "source": source,
                        "section": heading,
                        "text": f"Document: {source} | Section: {heading}\n\n{part}",
                    }
                )
                chunk_idx += 1

    return chunks


def load_and_chunk_folder(docs_dir: str = "docs") -> list[dict]:
    all_chunks: list[dict] = []
    folder = Path(docs_dir)
    for file_path in sorted(folder.rglob("*")):
        if file_path.suffix.lower() in {".md", ".mdx", ".txt", ".pdf"}:
            raw = load_document(file_path)
            all_chunks.extend(chunk_markdown_aware(raw, source=file_path.name))
    return all_chunks