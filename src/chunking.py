"""Two chunking strategies, used to compare a naive baseline against a
structure-aware approach. This contrast is one of the two "engineering
decisions" the eval harness quantifies (the other is retrieval method).
"""
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    section: str = "unknown"


def fixed_size_chunks(text: str, source: str, size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Naive baseline: slide a fixed-width window over the raw text, ignoring
    any document structure. A chunk can start mid-sentence and straddle two
    unrelated topics (e.g. end of Risk Factors, start of Legal Proceedings).
    """
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + size
        piece = text[start:end]
        chunks.append(Chunk(id=f"{source}-fixed-{idx}", text=piece, source=source))
        start += size - overlap
        idx += 1
    return chunks


ITEM_HEADER_RE = re.compile(r"\n\s*(Item\s+\d+[A-Z]?\.?\s*[-–—]?\s*[A-Za-z ,&]*)\n", re.IGNORECASE)


def section_aware_chunks(text: str, source: str, target_size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Splits on 10-K 'Item N' headers first (Item 1 Business, Item 1A Risk
    Factors, Item 7 MD&A, ...), then recursively on paragraph boundaries
    within each section, so a chunk never straddles two unrelated topics.
    Falls back to fixed-size chunking if no Item headers are found (e.g. a
    malformed filing).
    """
    matches = list(ITEM_HEADER_RE.finditer(text))
    if not matches:
        return fixed_size_chunks(text, source, size=target_size, overlap=overlap)

    sections = []
    for i, m in enumerate(matches):
        header = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((header, text[start:end]))

    chunks = []
    for sec_idx, (header, body) in enumerate(sections):
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        buf = ""
        piece_idx = 0
        for para in paragraphs:
            if len(buf) + len(para) > target_size and buf:
                chunks.append(Chunk(id=f"{source}-sec{sec_idx}-{piece_idx}", text=buf, source=source, section=header))
                buf = buf[-overlap:] if overlap else ""
                piece_idx += 1
            buf += ("\n\n" if buf else "") + para
        if buf:
            chunks.append(Chunk(id=f"{source}-sec{sec_idx}-{piece_idx}", text=buf, source=source, section=header))
    return chunks
