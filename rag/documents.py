"""Load scholarship rules and split them into chunks that can be cited."""
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

WORDS_PER_CHUNK = 120
OVERLAP = 30


@dataclass(frozen=True)
class Chunk:
    id: str
    scheme: str
    section: str
    text: str
    source: str
    aliases: tuple[str, ...] = field(default=())


def load_markdown(path: Path) -> list[Chunk]:
    """One chunk per '## ' section, so every citation points to a single rule."""
    _, header, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in header.strip().splitlines())
    aliases = tuple(a.strip().lower() for a in meta["aliases"].split(","))
    chunks = []
    for part in body.split("## ")[1:]:
        section, text = part.split("\n", 1)
        chunks.append(Chunk(f"{path.stem}#{section.strip()}", meta["scheme"], section.strip(),
                            " ".join(text.split()), meta["source"], aliases))
    return chunks


def load_pdf(path: Path) -> list[Chunk]:
    """Overlapping word windows per page. Scanned pages without text are skipped."""
    chunks = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        words = (page.extract_text() or "").split()
        start = 0
        while start < len(words):
            text = " ".join(words[start:start + WORDS_PER_CHUNK])
            chunks.append(Chunk(f"{path.stem}#p{number}w{start}", path.stem, f"Page {number}",
                                text, path.name, (path.stem.lower().replace("_", " "),)))
            if start + WORDS_PER_CHUNK >= len(words):
                break
            start += WORDS_PER_CHUNK - OVERLAP
    return chunks


def load_folder(folder: Path) -> list[Chunk]:
    chunks = [c for p in sorted(folder.glob("*.md")) for c in load_markdown(p)]
    chunks += [c for p in sorted((folder / "pdfs").glob("*.pdf")) for c in load_pdf(p)]
    if not chunks:
        raise ValueError(f"No documents found in {folder}")
    return chunks
