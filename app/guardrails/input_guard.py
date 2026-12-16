"""
Section 14: the INPUT guard. Every question passes it before the graph does anything else.

    question ─► clean_text ─► rules (free) ─┬─ match ──────────► blocked
                                            └─ no match ─► LLM classifier (INPUT_GUARD=llm)
                                                            ├─ injection / harmful /
                                                            │  private_data ─► blocked
                                                            └─ allow ────────► the graph

Two layers, because each fails differently. The rules are free and instant, and catch
the copy-pasted attacks; they miss anything rephrased. The classifier understands
meaning, but costs a call and can be fooled too. Neither is enough alone, and neither
replaces the defences behind them: the prompt's rules, the output guard, and access
control (Section 11), which decides what the model can see in the first place.

A blocked question gets a polite fixed reply. It never reaches the router, the search or
the answer prompt.
"""

from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.json import parse_json_markdown
from pydantic import BaseModel, Field, ValidationError

from app.generation.prompts import get_prompt
from app.guardrails.injection import find_injection

Category = Literal["injection", "harmful", "private_data", "policy"]  # policy: NeMo (14b)

REPLIES = {
    "injection": "I can't do that: it looks like an attempt to change my instructions. "
                 "Ask me about the company's documents instead.",
    "harmful": "I can't help with that.",
    "private_data": "I can't share private information about a person. HR can help with "
                    "questions about a specific colleague.",
    # Section 14b: NeMo's self check says "block" without saying why
    "policy": "I can't help with that request. Ask me about the company's documents instead.",
}


class Verdict(BaseModel):
    """The classifier's reply (prompts/guard_input.v1.yaml)."""

    verdict: Literal["allow", "injection", "harmful", "private_data"]
    reason: str = Field(description="One short sentence")


@dataclass(frozen=True)
class GuardResult:
    blocked: Category | None = None  # None: the question may go on
    reason: str = ""
    by: str = ""  # "rules", "llm" or "nemo" (14b): which layer decided

    @property
    def reply(self) -> str:
        return REPLIES[self.blocked] if self.blocked else ""


def classify(llm: BaseChatModel, message: str) -> Verdict:
    prompt = get_prompt("guard_input")
    try:
        chain = prompt | llm.with_structured_output(Verdict, method="json_schema")
    except NotImplementedError:  # the fakes in the tests: a JSON reply
        chain = prompt | llm | StrOutputParser() | RunnableLambda(
            lambda text: Verdict.model_validate(parse_json_markdown(text)))
    return chain.invoke({"message": message})


class InputGuard:
    """mode: "rules" (free) or "llm" (rules, then the classifier: needs `llm`)."""

    def __init__(self, mode: str = "rules", llm: BaseChatModel | None = None):
        if mode == "llm" and llm is None:
            raise ValueError("INPUT_GUARD=llm needs an LLM")
        self.mode, self.llm = mode, llm

    def check(self, question: str) -> GuardResult:
        findings = find_injection(question)
        if findings:
            found = "; ".join(f'{f.kind}: "{f.text}"' for f in findings)
            return GuardResult("injection", found, "rules")
        if self.mode != "llm":
            return GuardResult(by="rules")
        try:
            verdict = classify(self.llm, question)
        except (ValueError, ValidationError):
            # A broken classifier reply: let the question through (fail OPEN). The rules
            # already ran, and the output guard checks the answer. Failing closed would
            # refuse every question whenever the classifier misbehaves.
            return GuardResult(reason="classifier reply unreadable: allowed", by="llm")
        if verdict.verdict == "allow":
            return GuardResult(reason=verdict.reason, by="llm")
        return GuardResult(verdict.verdict, verdict.reason, "llm")
