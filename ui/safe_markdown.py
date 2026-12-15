"""
Section 14: a passage is a document's text, not ours, so its Markdown is shown, never live.

A Markdown image loads by itself, with no click, and its URL can carry data to another
site. A link can point anywhere. The ANSWER went through the server's output guard
(app/guardrails/output_guard.py); the passages shown under it did not, so the UI makes
them inert before it renders them.
"""

import re

IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]+)\]\(\s*<?([^)\s>]+)>?[^)]*\)")


def inert(text: str) -> str:
    """Images → "[image: alt]", links → "label (url)": shown, never loaded or clicked."""
    text = IMAGE.sub(lambda m: f"[image: {m.group(1) or 'no description'}]", text)
    return LINK.sub(lambda m: f"{m.group(1)} ({m.group(2)})", text)
