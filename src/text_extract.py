"""Cut the management report text out of one Swedish iXBRL annual report.

Only the narrative between the heading "Förvaltningsberättelse" and the income statement is kept. Most of
this text is plain page text, not tagged, so it is found by its headings. The signatories' names sit at the
end of the report and are not part of the slice. Tagged cover-page fields are not read here.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

MAX_CHARS = 30_000
START = re.compile("förvaltningsberättelse", re.IGNORECASE)
END = re.compile("resultaträkning", re.IGNORECASE)
MIN_CHARS = 200  # shorter slices are a table of contents entry, not the report itself


def visible_text(raw: bytes) -> str:
    """All text of an xhtml document with whitespace collapsed. Refuses entity declarations."""
    if b"<!ENTITY" in raw:
        raise ValueError("entity declarations are not accepted")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"not well-formed XML: {exc}") from exc
    return re.sub(r"\s+", " ", " ".join(root.itertext())).strip()


def management_report(text: str) -> str | None:
    """The longest stretch from a 'Förvaltningsberättelse' heading to the next 'Resultaträkning', or None."""
    best = None
    for start in START.finditer(text):
        end = END.search(text, start.end())
        if end is None:
            continue
        piece = text[start.end():end.start()].strip()
        if len(piece) >= MIN_CHARS and (best is None or len(piece) > len(best)):
            best = piece
    return best[:MAX_CHARS] if best else None


def extract(documents: list[bytes]) -> str | None:
    """Management report from a filing that holds one to three documents: the one with the most text wins."""
    found = []
    for raw in documents:
        try:
            piece = management_report(visible_text(raw))
        except ValueError:
            continue
        if piece:
            found.append(piece)
    return max(found, key=len) if found else None
