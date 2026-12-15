"""Metadata: the facts stored WITH each chunk, next to its text and vector.

| Key           | Set by        | Example                         | Used for                    |
|---------------|---------------|---------------------------------|-----------------------------|
| source        | loaders.py    | "northwind_handbook.md"         | citations, filtering        |
| file_type     | loaders.py    | "docx"                          | filtering, debugging        |
| title         | loaders.py    | "Travel and Expense Policy"     | citations (DOCX, HTML)      |
| page          | loaders.py    | 3 (0-based)                     | "Page 4" in citations (PDF) |
| row           | loaders.py    | 2                               | "Row 2" in citations (CSV)  |
| content_type  | loaders.py    | "text", "table" or "image"      | filtering, the UI (Sec. 10) |
| table, figure | loaders.py    | 1                               | "Table 1", "Figure 2" (PDF) |
| image         | loaders.py    | "report-p2-1.png"               | the UI shows the picture    |
| section       | chunker.py    | "Leave > Annual leave"          | citations, better retrieval |
| start_index   | chunker.py    | 1840                            | stable chunk ids            |
| ingested_at   | pipeline.py   | "2026-12-12"                    | freshness, re-ingest checks |
| tenant        | pipeline.py   | "northwind"                     | access control (Sec. 11)    |
| group         | pipeline.py   | "everyone" or "hr"              | access control (Sec. 11)    |

Section 3 uses these keys to FILTER searches (e.g. only file_type == "pdf").
"""

from collections.abc import Mapping


def source_label(metadata: Mapping) -> str:
    """A short, human-readable citation: handbook.md — Leave > Annual leave — Page 4.

    Section 10 adds tables and figures: report.pdf — Page 2 — Figure 1."""
    parts = [str(metadata.get("source", "unknown"))]
    if metadata.get("section"):
        parts.append(str(metadata["section"]))
    if isinstance(metadata.get("page"), int):
        parts.append(f"Page {metadata['page'] + 1}")  # stored 0-based, shown 1-based
    if isinstance(metadata.get("row"), int):
        parts.append(f"Row {metadata['row']}")
    if isinstance(metadata.get("table"), int):  # Section 10
        parts.append(f"Table {metadata['table']}")
    if isinstance(metadata.get("figure"), int):
        parts.append(f"Figure {metadata['figure']}")
    return " — ".join(parts)
