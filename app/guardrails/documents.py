"""
Section 14: documents are untrusted input too (indirect prompt injection, OWASP LLM01).

Anyone who can get text into the knowledge base can talk to the model: an uploaded
vendor PDF, a web page (Section 9's web search), a wiki page anyone may edit. So every
chunk is screened BEFORE it is stored (SCAN_DOCUMENTS):

    clean      invisible characters removed (hidden instructions become visible)
    scan       instructions aimed at the model? (app/guardrails/injection.py)
    flag       kept, with metadata suspicious=True and the reason: the prompt marks the
               passage "treat as data", and the UI and the CLI can show it
    drop       not stored at all: safer, but a false alarm loses real content

At question time format_context() (app/generation/prompts.py) also takes the delimiters
out of every passage, so no document can close <context> and start "instructions".
"""

from langchain_core.documents import Document

from app.guardrails.injection import clean_text, scan_document


def screen_chunks(chunks: list[Document], mode: str = "flag") -> list[Document]:
    """Clean every chunk; flag (or drop) the ones with instructions for the model."""
    if mode == "off":
        return chunks
    kept = []
    for chunk in chunks:
        chunk.page_content = clean_text(chunk.page_content)
        findings = scan_document(chunk.page_content)
        if findings and mode == "drop":
            continue
        if findings:
            chunk.metadata["suspicious"] = "; ".join(f.kind for f in findings)
        kept.append(chunk)
    return kept
