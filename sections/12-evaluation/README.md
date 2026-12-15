# 12 · Evaluation: measuring before you optimize

**Where it fits:** DocuMind is feature-complete (tag `v0.4`). Over eleven sections we added
hybrid search, rerankers, prompt versions, corrective RAG, an agent and multi-modal
ingestion, and we judged most of those changes by trying a few questions and reading the
answers. That doesn't scale, and it misleads: a change that fixes the question you tried
can break three you didn't.

Part 5 makes DocuMind production-ready, and it starts here, because **you can't improve
what you don't measure**. This section adds:

- **a golden dataset:** 36 questions with what a good answer needs, including questions
  the documents *can't* answer;
- **metrics:** retrieval (hit rate, recall@k, MRR) and answers (facts, refusals, citations),
  computed in plain Python, plus an **LLM-as-judge** for faithfulness, relevance and
  correctness;
- **synthetic questions:** an LLM drafts new ones from the documents, and a person reviews them;
- **RAGAS**, the open-source library, on the same answers;
- **a gate in CI:** every pull request is measured, and a drop in quality fails the check.

The app itself doesn't change in this section: it gets measured.

```mermaid
flowchart LR
    D["golden.v1.jsonl<br/>36 questions"] --> R["evals/run.py<br/>the real graph"]
    R --> M["metrics.py<br/>hit · recall · MRR<br/>facts · refusals"]
    R --> J["judge.py<br/>faithfulness<br/>relevance · correctness"]
    M --> P["report<br/>evals/reports/*.json"]
    J --> P
    P --> G{"below<br/>baseline.json?"}
    G -->|yes| X["CI fails<br/>no merge"]
    G -->|no| OK["merge"]
    style D fill:#3a3220,stroke:#D4A537
    style R fill:#3a3220,stroke:#D4A537
    style M fill:#3a3220,stroke:#D4A537
    style J fill:#3a3220,stroke:#D4A537
    style G fill:#3a3220,stroke:#D4A537
```

See what changed:

```bash
git diff 11-multi-tenant 12-evaluation --stat
git diff 11-multi-tenant 12-evaluation -- evals/ prompts/ .github/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 12.1 | Why measure: the evaluation loop | 🎓 Theory |
| 12.2 | Retrieval metrics: hit rate, recall@k, MRR | 🎓 Theory |
| 12.3 | Generation metrics: faithfulness, answer relevance, correctness | 🎓 Theory |
| 12.4 | The golden dataset | 🛠️ Code |
| 12.5 | Synthetic Q&A generation, and why a person still reviews it | 🛠️ Code |
| 12.6 | The metrics in code | 🛠️ Code |
| 12.7 | LLM-as-judge | 🛠️ Code |
| 12.8 | The runner: reports, comparisons, first results | 🛠️ Code |
| 12.9 | RAGAS on the same answers | 🛠️ Code |
| 12.10 | Evals in CI: block a merge if quality drops | 🛠️ Code |

---

## 🎓 12.1 Why measure: the evaluation loop

Every RAG system meets the same problem. You change the chunk size, ask three questions,
the answers look fine, and you ship. A week later someone notices that table questions
broke. Nobody asked a table question.

An **evaluation** replaces "it looked fine" with a number you can compare:

```
   a fixed set of questions ──► run the system ──► score every answer ──► one report
            ▲                                                                │
            └────────── change ONE thing, run again, compare the reports ◄───┘
```

Three rules make the loop work:

1. **The same questions every time.** Comparing two runs on different questions tells you
   nothing. The set is versioned (`golden.v1.jsonl`), and a new version is a new file.
2. **Change one thing per run.** `--set chunk_strategy=fixed` changes one setting and
   nothing else, so any difference comes from that setting.
3. **Measure the parts, not only the end.** "The answer is wrong" doesn't say *what* to fix.
   Retrieval metrics say whether the search found the chunk. Answer metrics say whether the
   model used it.

There are two kinds of evaluation, and a product needs both:

| | Offline (this section) | Online (Section 16) |
|---|---|---|
| Questions | a fixed golden set | real users' questions |
| Reference answers | yes, written by people | no |
| When | before a change ships | after, in production |
| Answers | "is this change better?" | "is it still good, for real users?" |

Offline evals are how you decide whether a change ships. Online monitoring (traces,
feedback, the reference-free metrics from 12.3) catches what the golden set didn't think of.
Good production questions then go back into the next golden set.

## 🎓 12.2 Retrieval metrics: hit rate, recall@k, MRR

The search returns a **ranked list** of chunks. Did it find the one with the answer, and
how high did it rank it?

| Metric | Question it answers | Example (answer in chunk 2 of 4) |
|---|---|---|
| **Hit rate @k** | Was the answer anywhere in the top k? | 1 |
| **Recall @k** | What share of ALL the needed chunks were in the top k? | 1 (one of one) |
| **Precision @k** | What share of the top k chunks were useful? | 0.25 (one of four) |
| **MRR** (mean reciprocal rank) | How high was the first useful chunk? 1/rank | 0.5 |
| **nDCG** | Like MRR, for graded relevance and several useful chunks | — |

Hit rate and recall differ only when a question needs **several** chunks. Take "What's the
meal allowance, and the hotel cap in London?". If only the meal chunk is found, hit = 1 but
recall = 0.5. MRR rewards putting the answer **first**, which matters because a model reads
the first passage more carefully than the fourth ("lost in the middle", Section 5).

DocuMind measures recall at **two** points:

```
retrieve (20 candidates) ──► rerank (top 4) ──► generate
      candidate recall              recall@k, hit rate, MRR
```

- **Candidate recall low:** the search never found it. Fix the search: chunking, hybrid,
  query transforms.
- **Candidate recall high but recall@k low:** it was found, then the reranker dropped it.
  Fix the reranker, or raise top_k.

Two numbers point you at which step to fix.

**How do we know which chunk has the answer?** The textbook way labels chunk ids. But chunk
ids change every time the chunking changes, which is exactly what we want to experiment
with. So the golden set stores **evidence text** instead: `"24 days of paid leave"` is in
*some* chunk whatever the chunk size, and a chunk "has the answer" when it contains that
text.

## 🎓 12.3 Generation metrics: faithfulness, answer relevance, correctness

Retrieval can be perfect and the answer still wrong. The answer has its own metrics:

| Metric | Question | Needs a reference? | How DocuMind measures it |
|---|---|---|---|
| **Faithfulness** (groundedness) | Is every claim in the answer supported by the passages? | no | LLM judge: list the claims, check each |
| **Answer relevance** | Does it answer THIS question? | no | LLM judge, rubric 1-5 |
| **Correctness** | Does it agree with the reference answer? | yes | LLM judge, rubric 1-5 · and `facts`, free |
| **Refusal accuracy** | Does it say "I don't know" when the documents don't say? | no | free: `answerable` is False |
| **Citation accuracy** | Is each quoted citation really in the passage it cites? | no | free: Section 5's check |

Each metric catches a different failure:

- **Faithfulness** catches **hallucination**: the passages say 24 days, the answer says 25.
  It needs no reference answer, so it also works in production on real questions.
- **Relevance** catches an answer that is true and grounded but answers something else.
- **Correctness** catches an answer that is faithful to the *wrong* passage.
- **Refusal accuracy** catches the most dangerous failure of all: a confident answer to a
  question the documents can't answer. A golden set without unanswerable questions never
  tests it.

There is no single quality number, so don't average these into one. A change that raises
correctness but lowers faithfulness has made the model guess better, which isn't the same
as making it more reliable.

## 🛠️ 12.4 The golden dataset

`evals/datasets/golden.v1.jsonl` holds one question per line:

```json
{"id": "pto-synonym", "kind": "synonym", "route": "documents",
 "question": "How much PTO do I get each year?",
 "reference": "24 days of paid leave per calendar year.",
 "facts": ["24"],
 "evidence": ["24 days of paid leave"],
 "sources": ["northwind_employee_handbook.md"]}
```

| Field | Used by | Meaning |
|---|---|---|
| `evidence` | retrieval metrics | text a retrieved chunk must contain. A list inside the list = all in one chunk |
| `facts` | `answer_correct` | strings the answer must contain, as whole words |
| `reference` | the correctness judge | a good answer, in words |
| `answerable` | refusal accuracy | `false`: the right answer is "I don't know" |
| `route` | route accuracy | documents, database or chat (Section 9's router) |
| `kind` | reading the report | what the question tests |
| `needs` | the runner | `image_descriptions`: skipped when that's off |

The 36 questions cover **every kind of question DocuMind claims to handle**, because a set
that only has easy questions only measures easy questions:

| Kind | # | Tests | Example |
|---|---|---|---|
| fact | 11 | the basics | "How long is probation?" |
| synonym | 5 | vector search (the words differ) | "What's the 2FA requirement?" |
| exact-term | 4 | keyword search (rare tokens) | "Which office is at Torstraße 88?" |
| table | 4 | Section 10's table chunks | "What's the hotel cap in Paris?" (→ "any other city") |
| multi-part | 1 | recall vs hit rate | meal allowance **and** London hotel |
| chart | 2 | Section 10's image descriptions | "Which office's engagement score fell?" |
| sql | 3 | the database route | "How many expense claims are still pending?" |
| unanswerable | 5 | "I don't know" | "What is the Wi-Fi password at the Berlin office?" |
| chat | 1 | the chat route | "Hi! What can you help me with?" |

Every fact was checked against the data: the SQL answers by running the query, the
document answers by finding the evidence in the loaded chunks. A test does that check on
every run (`test_every_evidence_string_is_really_in_one_chunk_of_the_documents`). A typo
in the evidence would make retrieval look broken when it isn't.

**Growing the set:** 30-50 questions is enough to catch big regressions, and too few for
small differences (one question = 3 points here). Add a question every time you find a
bug, including the question that showed it, and real questions from users once there are
some. Keep it **versioned**: never edit v1 after reports exist for it. Copy it to v2.

## 🛠️ 12.5 Synthetic Q&A generation, and why a person still reviews it

Writing 36 checked questions takes an afternoon. An LLM drafts them in a minute:

```bash
uv run python -m evals.synthetic --chunks 20        # → evals/datasets/candidates.jsonl
```

`evals/synthetic.py` samples chunks (with a fixed seed, so the run repeats), and asks
`prompts/synthetic_qa.v1.yaml` for a question, an answer, and **an exact quote** from
the chunk. The quote is the safety check:

```python
if normalize(draft.quote) not in normalize(chunk.page_content):
    dropped += 1  # the quote isn't in the chunk: the model made it up
```

A kept candidate gets `evidence = [quote]`, so it is measurable right away. But a
candidate is still only a **draft**:

- **It's too easy.** Generated questions copy the document's words ("What is the daily meal
  allowance during business travel?"), and keyword search loves that. Real people write
  "per diem". The prompt asks for everyday words. Check that it worked.
- **It's sometimes ambiguous or trivial.** "What does section 2 say?" isn't a question
  anyone asks.
- **It has no `facts` and no unanswerable questions.** A person adds those.
- **Same model writes and grades = homework graded by its author.** Review before trusting.

The workflow: generate → read every candidate → fix or delete → add `facts` → copy the good
ones into `golden.v2.jsonl`. RAGAS and similar tools generate richer sets (multi-hop
questions, personas). The same rule applies to them.

## 🛠️ 12.6 The metrics in code

`evals/metrics.py` is plain Python, with no LLM, so it's free, fast, and gives the same
result every run. The core is a few lines:

```python
def evidence_scores(evidence: list, chunks: list[str]) -> dict:
    found = [any(contains(item, chunk) for chunk in chunks) for item in evidence]
    ranks = [rank for rank, chunk in enumerate(chunks, start=1)
             if any(contains(item, chunk) for item in evidence)]
    return {"hit": float(any(found)),
            "recall": sum(found) / len(evidence),
            "rr": 1 / ranks[0] if ranks else 0.0}
```

Three details make the numbers trustworthy:

- **Normalize before comparing:** lowercase, one space, no thousands commas. "5,000 USD"
  in the document and "5000 usd" in the answer are the same fact.
- **Facts are whole words.** The fact "6" (Berlin's headcount) must not match "16" or
  "2026". `has_fact()` uses a regex with word boundaries.
- **"Doesn't apply" is not zero.** A chat question has no evidence. If it scored hit = 0,
  it would drag the hit rate down for nothing. Such metrics are `None` and left out of the
  average.

`score_example()` turns one answer into a row of metrics. `summarize()` averages the rows,
and `percentile()` gives latency p50 (typical) and p95 (the slow tail users remember).

## 🛠️ 12.7 LLM-as-judge

Some qualities need a reader: "is this claim in the passage?", "does it answer the
question?". An **LLM-as-judge** is a second model call that grades the answer. It's cheap,
fast and agrees with people surprisingly often, *if* you build it carefully.
`evals/judge.py` follows five rules:

1. **One narrow question per prompt.** Three prompt files, not one "rate this answer":
   `prompts/judge_faithfulness.v1.yaml`, `judge_relevance.v1.yaml`, `judge_correctness.v1.yaml`.
2. **A written rubric.** "5 = answers exactly the question asked, every part of it …
   1 = does not answer it". Without one, "4/5" means whatever the model feels like.
3. **Claims, not vibes.** Faithfulness doesn't ask "how faithful is it, 1-5?". It asks
   for the list of claims and a yes/no for each, then *we* compute supported / total:

   ```python
   claims = ask_judge(llm, "judge_faithfulness", Claims, ...).claims
   faithfulness = sum(c.supported for c in claims) / len(claims)
   ```

   The report keeps the unsupported claims, so you can read *what* was made up.
4. **Structured output with a reason.** Every rating comes with one sentence. When a score
   looks wrong, read the reason before you blame the answer.
5. **A strong, steady judge.** Temperature 0, and if you can, a stronger model than the one
   answering: `JUDGE_MODEL=gpt-4o` in `.env`.

Judges have known biases. Design around them:

| Bias | What happens | Defence here |
|---|---|---|
| Verbosity | longer answers score higher | rubric: "nothing off-topic" |
| Self-preference | a model likes its own style | `JUDGE_MODEL` can be another model |
| Leniency | 4/5 for everything | claim-level yes/no instead of a scale |
| Refusal penalty | "I don't know" rated irrelevant | refusals to unanswerable questions are not judged |

And the most important rule: **spot-check the judge.** Read ten reasons by hand before you
trust the averages. If you disagree with the judge often, fix the rubric, not the numbers.

## 🛠️ 12.8 The runner: reports, comparisons, first results

```bash
uv run python -m evals.run --free             # retrieval only, BM25 keywords: free
uv run python -m evals.run                    # the real pipeline + the judge
uv run python -m evals.run --no-judge         # the real pipeline, free metrics only
uv run python -m evals.run --set chunk_strategy=fixed      # measure ONE change
uv run python -m evals.run --only pto-synonym wfh --show   # look closely
uv run python -m evals.run --compare evals/reports/A.json evals/reports/B.json
```

**Full mode** does what the app does: it ingests `data/sample` into a fresh in-memory
vector store (with your `.env` settings: chunking, PDF parser, image descriptions), builds
the graph, and asks every question. It streams the graph with
`stream_mode=["updates", "values"]` to keep two things: what the `retrieve` node found
(candidates) and the final state (passages, answer, citations, route).

**Free mode** chunks the same documents and searches them with BM25 only. It needs no
embeddings, no LLM and no API key, so CI can run it on every pull request.

Every run writes `evals/reports/<time>-<mode>.json`, with the settings, the summary and
every question's answer and scores. The console shows the summary against the baseline,
then the questions to look at:

```
golden.v1.jsonl · free · 25 questions

metric               value  baseline   change
hit_rate              0.84      0.84    +0.00
recall                0.84      0.84    +0.00
mrr                   0.80      0.80    +0.00
candidate_recall      0.88      0.88    +0.00

Questions to look at (4):
  pto-synonym            evidence not retrieved
  mfa-synonym            evidence not retrieved
  wfh                    evidence not retrieved
  per-diem               evidence not retrieved
```

That's Section 3's lesson, now as a number: keyword search misses **every synonym
question**, and finds every exact term. Real runs on this branch, one change at a time:

| `--free --set ...` | hit rate | MRR | candidate recall |
|---|---|---|---|
| (defaults: markdown chunks, top_k 4) | 0.84 | 0.80 | 0.88 |
| `chunk_size=300` | 0.84 | **0.75** | 0.88 |
| `chunk_strategy=recursive` | 0.88 | 0.85 | 1.00 |
| `chunk_strategy=fixed` | **0.96** | 0.85 | 1.00 |
| `top_k=8` | 0.88 | 0.81 | 0.88 |
| `pdf_parser=text` | 0.80 | 0.76 | 0.84 |

Two lessons that no amount of "trying a few questions" would show:

- **The winner isn't the one you'd guess.** Plain `fixed` chunks beat `markdown` for
  keyword search on this set. But this is BM25 only, on 25 questions: one question is
  4 points. Before switching, run the **full** evaluation. The vector search and the
  reranker might disagree.
- **`chunk_size=300` keeps the hit rate but lowers MRR.** The answer is still found, just
  lower in the list. Hit rate alone would have called it harmless.

## 🛠️ 12.9 RAGAS on the same answers

[RAGAS](https://docs.ragas.io) is the most used open-source library for RAG evaluation.
It's a good second opinion, and its numbers are comparable with other teams' write-ups.
`evals/ragas_eval.py` scores a saved full report, so it reuses the same answers and asks
nothing again:

```bash
uv run python -m evals.run                                    # → evals/reports/...-full.json
uv run --with ragas python -m evals.ragas_eval evals/reports/<that file>.json
```

`uv run --with ragas` installs RAGAS for that one command. It isn't a project dependency
because it's big and its API changes between versions (this was written against 0.4).

| Ours | RAGAS | Difference |
|---|---|---|
| `faithfulness` | `faithfulness` | the same idea: claims supported by the contexts |
| `answer_relevance` | `answer_relevancy` | RAGAS generates questions *from* the answer and compares them with the real one by embeddings |
| `recall` (evidence) | `context_recall` | RAGAS checks the reference's claims against the contexts with an LLM: no evidence strings needed |
| `correctness` | `factual_correctness` | RAGAS: claim-level precision/recall (F1) against the reference |

Why keep our own at all? Ours fit on two screens, so you know exactly what each number
means and can change it. A library metric is a black box until you read its prompts. Use
both: when they disagree, find out why.

## 🛠️ 12.10 Evals in CI: block a merge if quality drops

`.github/workflows/evals.yml` runs on every pull request, with two jobs:

| Job | Runs | Needs | Cost |
|---|---|---|---|
| **Retrieval eval (free)** | `evals.run --free --gate` | nothing | free, ~10 s |
| **Full eval** | `evals.run --gate` | the `OPENAI_API_KEY` repository secret | a few cents |

Without the secret (or on a pull request from a fork, which never gets secrets), the full
job is skipped with a notice and the free gate still runs. The full report is uploaded as
an artifact of the run.

**The gate** is `evals/baseline.json`, a file reviewed like code:

```json
"free": {
  "floors":    {"hit_rate": 0.8, "recall": 0.8, "mrr": 0.7},
  "tolerance": {"hit_rate": 0.0, "recall": 0.0, "mrr": 0.0, "candidate_recall": 0.0},
  "metrics":   {"hit_rate": 0.84, "recall": 0.84, "mrr": 0.8, "candidate_recall": 0.88}
}
```

- **floors:** the bar the team agreed on. Below it always fails.
- **metrics:** the last accepted run. A drop bigger than the **tolerance** fails, even above
  the floor. That's a regression someone should look at.
- **tolerance:** 0 for the free mode, because BM25 gives the same result every time, so
  any drop is real. 0.05-0.10 for the full mode, because LLM answers vary a little from run
  to run.

Try it: `uv run python -m evals.run --free --set chunk_size=300 --gate`. It prints
`GATE FAILED: mrr = 0.75, was 0.80` and exits with code 1, which is what fails a CI job.

**Improved something?** Run with `--save-baseline` and commit the new `baseline.json` *in
the same pull request*. The reviewer sees the numbers move in the diff. To make the check
a real merge blocker, turn on branch protection: GitHub → Settings → Branches → "Require
status checks to pass" → pick the Evals jobs.

The full baseline starts empty (`"metrics": null`): until the first real run only the
floors apply. Your first job is to run `uv run python -m evals.run --save-baseline`
with your key and commit the result.

## 🛠️ What changed in the code

```
evals/                            ← NEW
├── datasets/golden.v1.jsonl      ← 36 questions: facts, evidence, references, refusals
├── dataset.py                    ← Example · load_dataset (errors name the line) · save
├── metrics.py                    ← hit · recall@k · MRR · facts · refusals · citations ·
│                                   latency · summarize · compare · gate
├── judge.py                      ← LLM-as-judge: faithfulness (claims), relevance, correctness
├── synthetic.py                  ← draft Q&A from chunks; quotes checked; for review
├── run.py                        ← free / full runs · reports · --set · --compare · --gate
├── ragas_eval.py                 ← a full report scored by RAGAS (uv run --with ragas)
└── baseline.json                 ← floors, tolerances and the last accepted metrics
prompts/judge_faithfulness.v1.yaml  ← NEW (and judge_relevance, judge_correctness)
prompts/synthetic_qa.v1.yaml      ← NEW
.github/workflows/evals.yml       ← NEW: free gate on every PR · full gate with the secret
app/config.py                     ← + JUDGE_MODEL
ui/architecture.py                ← the "Evaluation" chart
tests/test_evals.py               ← NEW: 44 tests, offline (fake models)
.gitignore                        ← evals/reports/ · evals/datasets/candidates*.jsonl
```

---

## ▶️ Try it

Free, no API key:

```bash
uv sync
uv run python -m evals.run --free
uv run python -m evals.run --free --set chunk_strategy=fixed
uv run python -m evals.run --free --set chunk_size=300 --gate     # fails: MRR dropped
uv run pytest tests/test_evals.py -q
```

With `OPENAI_API_KEY` in `.env` (about 5 calls per question, a few cents with gpt-4o-mini):

```bash
uv run python -m evals.run --show                     # the real pipeline, judged
uv run python -m evals.run --save-baseline            # accept it as the full baseline
uv run python -m evals.run --set reranker=none        # what does the reranker buy?
uv run python -m evals.run --compare evals/reports/<first>.json evals/reports/<second>.json
uv run python -m evals.synthetic --chunks 10          # draft new questions, then review them
uv run --with ragas python -m evals.ragas_eval evals/reports/<a full report>.json
```

Read a full report's rows for the questions marked ✗: the answer, the judge's reasons and
the unsupported claims show *why* each one failed. **🏗️ Architecture** in the UI has the
new "Evaluation" chart.

## ✍️ Exercises

1. Run the full evaluation with `RERANKER=llm`, then `none`, then `cross-encoder`. Fill in a
   table: recall@k, MRR, answer correctness, latency p95. Is the reranker worth its latency?
2. Add five questions to a new `golden.v2.jsonl`: two more unanswerable ones, one that needs
   two documents, and two from `evals.synthetic` (reviewed!). Did any metric move?
3. Run the same full evaluation three times without changing anything. How much does each
   metric vary? Use that to set the full-mode tolerances in `baseline.json`.
4. Set `JUDGE_MODEL=gpt-4o` and compare its faithfulness and correctness with gpt-4o-mini's
   on the same answers. Read ten reasons where they disagree: which judge do you believe?
5. Add **precision@k** to `metrics.py` (share of the top k chunks that contain any evidence)
   and to the summary. Which setting raises recall but lowers precision?
6. Make the full CI job run only when `app/`, `prompts/`, `evals/` or `data/` change
   (`on.pull_request.paths`). What does that break if the job is a required check?

## ⏭️ Still missing

We can now measure the system, and CI guards the measurements. The unit tests have grown
section by section, though, and nobody has designed them as a whole. **Next:** 13 ·
Testing AI systems in depth (fake providers, integration tests with a real vector
database, testing non-deterministic outputs) → `git checkout 13-testing`
