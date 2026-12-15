"""Section 13: property-based tests. Instead of a few examples, a RULE that must hold for
every input, checked on hundreds of inputs that Hypothesis makes up, including the nasty
ones (empty, unicode, huge numbers, stray brackets).

Most useful for the code around the model: whatever the model replies, the parser must
not crash; whatever a document says, the chunker must not lose or move text.
When Hypothesis finds a failing input, it shrinks it to the smallest one and prints it.
"""

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from langchain_core.documents import Document

from app.generation.citations import quote_in
from app.generation.generator import Grades, RagAnswer, parse_answer, parse_grades
from app.generation.prompts import format_context
from app.ingestion.chunker import split_documents
from app.tools.database import UnsafeQuery, check_sql
from evals.metrics import has_fact

FAST = settings(max_examples=150, deadline=None,
                suppress_health_check=[HealthCheck.too_slow])

# Text the way documents and replies look: words, numbers, punctuation, newlines.
word = st.text(st.characters(categories=("L", "N")), min_size=1, max_size=12)
sentence = st.lists(word, min_size=1, max_size=15).map(" ".join)
paragraph = st.lists(sentence, min_size=1, max_size=6).map(". ".join)
document = st.lists(paragraph, min_size=1, max_size=6).map("\n\n".join)


# ---------------------------------------------------------------
# Whatever the model says, the parsers return something usable
# ---------------------------------------------------------------
@FAST
@given(st.text())
def test_any_reply_becomes_an_answer(reply):
    answer = parse_answer(reply)
    assert isinstance(answer, RagAnswer)
    assert all(c.passage >= 0 for c in answer.citations)


@FAST
@given(st.lists(st.integers(1, 20), max_size=8), sentence)
def test_plain_text_citations_are_the_bracket_numbers_once_each(numbers, text):
    reply = text + " " + " ".join(f"[{n}]" for n in numbers)
    cited = [c.passage for c in parse_answer(reply).citations]
    assert cited == list(dict.fromkeys(numbers))  # first-seen order, no repeats


@FAST
@given(st.text())
def test_any_grading_reply_becomes_grades(reply):
    assert isinstance(parse_grades(reply), Grades)


# ---------------------------------------------------------------
# The SQL wall: nothing but one SELECT gets through
# ---------------------------------------------------------------
# Random text almost never starts with "select", so st.text() alone would never test the
# interesting case. Build SQL-like strings: a first keyword, then SQL-ish characters.
sql_like = st.tuples(
    st.sampled_from(["SELECT", "select", "  With x AS (SELECT 1)", "DROP", "DELETE FROM",
                     "update", "PRAGMA", ""]),
    st.text(alphabet="abc xyz;*=,'()-\n", max_size=40),
).map(" ".join)


@FAST
@given(sql_like)
def test_whatever_passes_the_sql_check_is_one_select(sql):
    try:
        checked = check_sql(sql)
    except UnsafeQuery:
        return
    assert ";" not in checked
    assert checked.split(None, 1)[0].lower() in {"select", "with"}


@FAST
@given(sentence, st.sampled_from(["DROP TABLE x", "DELETE FROM x", "UPDATE x SET a=1"]))
def test_a_second_statement_is_always_refused(select_part, attack):
    try:
        check_sql(f"SELECT {select_part}; {attack}")
    except UnsafeQuery:
        return
    raise AssertionError("two statements got through")


# ---------------------------------------------------------------
# Chunking: no text lost, every chunk where it says it is
# ---------------------------------------------------------------
@FAST
@given(document, st.sampled_from(["fixed", "recursive"]), st.integers(40, 300))
def test_every_chunk_is_found_at_its_start_index(text, strategy, size):
    # Citations, parent chunks and chunk ids all rely on start_index being right.
    chunks = split_documents([Document(text, metadata={"source": "a.md"})], size, size // 5,
                             strategy)
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        assert text[start:start + len(chunk.page_content)] == chunk.page_content
        assert chunk.metadata["source"] == "a.md"


@FAST
@given(document, st.integers(40, 300))
def test_recursive_chunks_fit_and_lose_no_word(text, size):
    chunks = split_documents([Document(text)], size, size // 5, "recursive")
    assert all(len(c.page_content) <= size for c in chunks if " " in c.page_content)
    kept = " ".join(c.page_content for c in chunks)
    assert all(w in kept for w in text.split())


# ---------------------------------------------------------------
# The prompt's context, quotes and facts
# ---------------------------------------------------------------
@FAST
@given(st.lists(sentence, min_size=1, max_size=8))
def test_every_passage_is_numbered_once_in_the_prompt(texts):
    context = format_context([Document(t, metadata={"source": "a.md"}) for t in texts])
    for i, text in enumerate(texts, start=1):
        assert f"[{i}] (source: a.md)\n{text}" in context
    assert f"[{len(texts) + 1}]" not in context


@FAST
@given(document, st.data())
def test_a_piece_copied_from_a_passage_is_found_in_it(passage, data):
    start = data.draw(st.integers(0, len(passage) - 1))
    end = data.draw(st.integers(start + 1, len(passage)))
    quote = passage[start:end]
    if any(ch.isalnum() for ch in quote):
        assert quote_in(quote, passage)


@FAST
@given(st.integers(0, 9), st.integers(0, 999))
def test_a_number_never_matches_inside_a_bigger_number(digit, number):
    assert not has_fact(str(number), f"total {digit}{number} USD")
    assert has_fact(str(number), f"total {number} USD")
