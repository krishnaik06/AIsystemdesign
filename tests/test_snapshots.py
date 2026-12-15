"""Section 13: snapshot tests. What EXACTLY does the model receive?

The prompt files are only half of a request. Code fills them in: numbers the passages,
labels their sources, trims the history, adds the database schema. A change there (a new
metadata field in source_label, a different history limit) silently changes every
prompt, and with it the answers.

So each test runs the real code against a ScriptedLLM and compares what the model was
sent with a file in tests/snapshots/. Any difference fails, with the diff. If the change
is intended:

    uv run pytest tests/test_snapshots.py --update-snapshots
    git diff tests/snapshots/          # read it: this is what the model will now see

The snapshot then goes into the same pull request as the change, where a reviewer sees it.
"""

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from app.generation.generator import (
    classify_question,
    generate_answer,
    grade_documents,
    write_sql,
)
from tests.fakes import ScriptedLLM, answer_json, grades_json

PASSAGES = [
    Document("Every full-time employee receives 24 days of paid leave per calendar year.",
             metadata={"source": "northwind_employee_handbook.md",
                       "section": "3. Leave Policy > 3.1 Paid Leave"}),
    Document("Revenue grew 18% to 42.6 million USD.",
             metadata={"source": "northwind_annual_report_2026.pdf", "page": 3}),
]
HISTORY = [HumanMessage("Hi, I joined last week."), AIMessage("Welcome! Ask me anything.")]


def test_the_answer_request(snapshot):
    llm = ScriptedLLM(replies=[answer_json("24 days [1].", (1, "24 days"))])
    generate_answer(llm, "How many days of leave do I get?", PASSAGES, HISTORY)
    snapshot("rag_answer", llm.prompts[0])


def test_the_router_request(snapshot):
    llm = ScriptedLLM(replies=["documents"])
    classify_question(llm, "How many days of leave do I get?", HISTORY)
    snapshot("router", llm.prompts[0])


def test_the_grading_request(snapshot):
    llm = ScriptedLLM(replies=[grades_json(1)])
    grade_documents(llm, "How many days of leave do I get?", PASSAGES)
    snapshot("grade", llm.prompts[0])


def test_the_sql_request(snapshot):
    llm = ScriptedLLM(replies=["SELECT COUNT(*) FROM offices"])
    schema = "CREATE TABLE offices (office TEXT, city TEXT, parking TEXT)"
    write_sql(llm, "How many offices are there?", schema, feedback="")
    snapshot("sql", llm.prompts[0])
