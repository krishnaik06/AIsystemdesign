"""
The "Memory" view (Section 8): what the LLM will see of this conversation.

Everything comes from GET /sessions/{id}: the full transcript the server keeps, and
`memory`, the part of it that goes into the next prompt (summary + latest messages,
within the token budget). Context engineering, made visible.
"""

import html

import streamlit as st


def render(session: dict | None) -> None:
    """session = GET /sessions/{id}, or None before the first question."""
    st.markdown("### 🧠 What the model remembers")
    if session is None:
        st.info("Ask a question first: the conversation is stored on the server from the "
                "first message, and this view shows what each prompt gets of it.")
        return

    memory, messages = session["memory"], session["messages"]
    st.caption(f"Conversation “{session['title']}” · id `{session['id']}`")

    stored, summarized = len(messages), memory["summarized"]
    window, tokens, budget = memory["window"], memory["window_tokens"], memory["max_tokens"]
    left, middle, right = st.columns(3)
    left.metric("Messages stored", stored, help="The full transcript, kept by the server")
    middle.metric("In the summary", summarized,
                  help="The oldest messages, replaced in the prompt by the summary")
    right.metric("Sent word for word", len(window),
                 help="The latest messages, as many as fit in the budget")
    st.progress(min(tokens / budget, 1.0),
                text=f"Next prompt: about {tokens} of {budget} history tokens "
                     f"(HISTORY_MAX_TOKENS)")

    st.markdown("#### 1 · Summary of the older messages")
    if memory["summary"]:
        with st.container(border=True):
            st.markdown(html.escape(memory["summary"]))  # model output: text, not HTML
    else:
        waiting = memory["summarize_after"] - (stored - summarized)
        st.caption(f"No summary yet. More than {memory['summarize_after']} messages not yet "
                   f"summarized starts one ({max(waiting + 1, 1)} more to go). Then all but "
                   f"the latest {memory['keep_recent']} are summarized.")

    st.markdown("#### 2 · The latest messages, word for word")
    if not window:
        st.caption("Nothing yet.")
    for message in window:
        icon = "🧑" if message["role"] == "user" else "🤖"
        st.markdown(f"{icon} {html.escape(message['content'][:400])}")

    st.markdown("#### 3 · Then the retrieved passages and the new question")
    st.caption("The prompt file puts the system instructions first, then 1 and 2 as the "
               "conversation, then the passages and the question. Older messages that are "
               "neither summarized nor in the window are not sent at all, but the server "
               "still keeps them: switch back to 💬 Chat to see the whole conversation.")
