"""
Section 12: evaluation. Measure DocuMind before changing it.

    evals/datasets/golden.v1.jsonl   the golden dataset: questions + what a good answer needs
    evals/dataset.py                 load and check it
    evals/metrics.py                 retrieval + answer metrics: plain Python, no LLM
    evals/judge.py                   LLM-as-judge: faithfulness, relevance, correctness
    evals/synthetic.py               draft new questions from the documents (for review)
    evals/run.py                     run everything, write a report, gate on a baseline
    evals/ragas_eval.py              the same report, scored by RAGAS (optional)
"""
