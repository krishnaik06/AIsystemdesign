"""
Context engineering: which part of a conversation goes into the prompt.

The prompt has a limited budget, and every token in it costs money and attention. So a
long conversation is never sent whole. What the LLM sees, in this order:

    system instructions                       (the prompt file)
    summary of the older messages             one system message, once there is a summary
    the latest messages, word for word        as many as fit in HISTORY_MAX_TOKENS
    (the retrieved passages) + the question   (the prompt file)

Why this order: the summary is background, so it comes first; the latest messages are
what a follow-up like "and for part-timers?" refers to, so they sit right before the
question. Trimming drops the OLDEST messages first, and never leaves the window
starting with an assistant reply that has lost its question.
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from app.memory.store import Session, StoredMessage

SUMMARY_INTRO = "Summary of the earlier conversation:\n"


def to_messages(stored: list[StoredMessage]) -> list[BaseMessage]:
    """Stored messages → LangChain messages, ready for a prompt's history placeholder."""
    kinds = {"user": HumanMessage, "assistant": AIMessage}
    return [kinds[m.role](m.content) for m in stored]


def count_tokens(messages: list[BaseMessage]) -> int:
    """An estimate (about 4 characters per token), fast and with no tokenizer to load.
    Close enough for a budget; exact counts need the model's own tokenizer."""
    return count_tokens_approximately(messages)


def context_window(session: Session, max_tokens: int) -> list[BaseMessage]:
    """The history to send with the next question: summary + latest messages, in budget."""
    summary = [SystemMessage(SUMMARY_INTRO + session.summary)] if session.summary else []
    latest = to_messages(session.messages[session.summarized:])
    return trim_messages(
        summary + latest,
        max_tokens=max_tokens,
        strategy="last",  # keep the newest messages, drop from the start
        token_counter=count_tokens,
        include_system=True,  # the summary stays, whatever is dropped
        start_on="human",  # the window starts with a question, not a dangling answer
    )
