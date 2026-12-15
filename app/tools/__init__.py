"""
Tools (Section 9): sources the graph can use besides the company documents.

    web.py        web search: duckduckgo (no key) or tavily → Documents
    database.py   the company database: SQLite, read-only, one SELECT at a time → a Document
    agent.py      the same sources as LangChain tools, for the agent (ORCHESTRATION=agent)

Every tool returns Documents, like the retriever does. So one generate node answers from
any source, with the same numbered passages, citations and quote checks.
"""
