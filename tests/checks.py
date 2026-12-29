"""Section 13: how to test an answer that is different every time.

A real model may say "24 days", "twenty-four days" or "You get 24 days of paid leave [1]."
for the same question, and the next run may differ again. `assert answer == "..."` would
fail at random. So the tests check PROPERTIES that every good answer has, and allow for
the odd bad run:

    1. properties, not strings    answer_problems(): cites real passages, quotes really
                                  appear in them, contains the fact, or says "I don't know"
    2. meaning, not words         similarity(): close to a reference answer, by embeddings
    3. k out of n, not 1 of 1     most_runs(): run it n times, need k to pass, and report
                                  what went wrong in the others
    4. a judge for the rest       evals/judge.py (Section 12): faithfulness, correctness

Each check returns a list of PROBLEMS ([] = passed) instead of asserting, so one failing
run can say everything that was wrong with it, and k-of-n can count runs.

Everything here is tested offline in tests/test_testing.py, then used for real in
tests/live/.
"""

from collections.abc import Callable

from langchain_core.embeddings import Embeddings

from app.generation.generator import NO_ANSWER
from evals.metrics import has_fact
from tests.fakes import cosine

Problems = list[str]


def answer_problems(result: dict, *, facts: tuple[str, ...] = (),
                    answerable: bool = True) -> Problems:
    """What is wrong with one answer from the graph (its final state).

    answerable=True: says the facts (whole words, any wording around them), cites at
    least one passage, and every quote is really in the passage it cites.
    answerable=False: says it doesn't know, and cites nothing.
    """
    answer, citations = result.get("answer", ""), result.get("citations", [])
    problems = []
    if not answerable:
        if result.get("answerable", True) or NO_ANSWER[:12] not in answer:
            problems.append(f"should have said it doesn't know, said: {answer[:120]!r}")
        if citations:
            problems.append(f"cited {len(citations)} passages for an unanswerable question")
        return problems

    if result.get("answerable") is False:
        problems.append(f"said it doesn't know: {answer[:120]!r}")
    problems += [f"missing the fact {fact!r}" for fact in facts if not has_fact(fact, answer)]
    if not citations:
        problems.append("no citations")
    problems += [f"quote not in passage [{c['passage']}]: {c['quote']!r}"
                 for c in citations if c.get("verified") is False]
    return problems


def similarity(embeddings: Embeddings, text: str, reference: str) -> float:
    """How close two texts are in MEANING: cosine of their embeddings (1 = same)."""
    a, b = embeddings.embed_documents([text, reference])
    return cosine(a, b)


def similar_problems(embeddings: Embeddings, text: str, reference: str,
                     at_least: float) -> Problems:
    score = similarity(embeddings, text, reference)
    return [] if score >= at_least else [f"similarity {score:.2f} < {at_least}: {text[:120]!r}"]


def most_runs(check: Callable[[], Problems], runs: int = 5, need: int = 4) -> Problems:
    """Run `check` `runs` times; [] if at least `need` runs had no problems.

    Why not just retry until it passes? A flaky test that passes on the third try hides a
    model that is wrong 2 times out of 3. k-of-n fixes the bar in advance, and the report
    lists every failed run, so a slow slide in quality is visible.
    """
    failed = []
    for run in range(1, runs + 1):
        problems = check()
        if problems:
            failed.append(f"run {run}: " + "; ".join(problems))
        if len(failed) > runs - need:  # can no longer reach `need`: stop paying for runs
            break
    if len(failed) <= runs - need:
        return []
    return [f"fewer than {need} of {runs} runs passed"] + failed
