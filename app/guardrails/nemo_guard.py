"""
Section 14b: NeMo Guardrails as DocuMind's guardrails, on the input and on the output.

    INPUT_GUARD=nemo
    question ─► our rules (free) ─┬─ match ─────────────────────────► blocked (rules)
                                  └─ no match ─► NeMo "self check input"
                                                  ├─ BLOCKED ─► blocked (nemo)
                                                  └─ PASSED ──► the graph

    NEMO_OUTPUT_CHECK=true
    answer ─► our output guard (redact, strip, grounding: free) ─► NeMo "self check output"
                                                                    ├─ BLOCKED ─► withheld
                                                                    └─ PASSED ──► the user

NeMo Guardrails (NVIDIA, open source) is a framework for rails around an LLM app. The
policy lives in a config folder (app/guardrails/nemo_config/): which model, which rails
run on the input and the output, and the prompts they use. Same idea as Section 14's
classifier, different packaging:

    Section 14 (our code)              NeMo Guardrails
    prompts/guard_input.v1.yaml        nemo_config/prompts.yml: self_check_input
    InputGuard.check()                 Guardrails.check(messages) → PASSED / BLOCKED
    a category + a reason              blocked or not, and which rail blocked

Our free, exact checks stay in front (rules, redaction): a regex is instant and never
"changes its mind". NeMo adds the judgement calls that need a model.

What you get from the framework: a catalogue of ready rails (self checks, fact checking,
jailbreak heuristics, PII with Presidio, third-party safety models), and an evaluation
tool (evals/nemo_eval.py). What you give up: a dependency to keep up with (this file is
written for 0.25), and less control over the details. Measure on YOUR attack set before
choosing: `evals.attacks --compare`.

NeMo is optional:  uv sync --extra nemo
"""

import asyncio
import atexit
import contextlib
import threading
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from app.guardrails.injection import find_injection
from app.guardrails.input_guard import GuardResult

CONFIG_DIR = Path(__file__).resolve().parent / "nemo_config"
WITHHELD = "I can't share that answer. Please ask HR or IT directly."


def load_config(config_dir: Path = CONFIG_DIR, model: str | None = None,
                api_key: str | None = None):
    """The NeMo config, with DocuMind's model and key filled in (never written to disk)."""
    try:
        from nemoguardrails import RailsConfig
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError("NeMo Guardrails is not installed: uv sync --extra nemo") from exc

    config = RailsConfig.from_path(str(config_dir))
    models = []
    for m in config.models:
        if m.type == "main":
            params = dict(m.parameters or {})
            if api_key:
                params["api_key"] = api_key  # the key may live only in .env
                params["base_url"] = "https://openrouter.ai/api/v1"
            m = m.model_copy(update={"model": model or m.model, "parameters": params})
        models.append(m)
    return config.model_copy(update={"models": models})


class NemoRails:
    """One NeMo Guardrails app, and the event loop all its calls run on.

    NeMo is async inside, and its HTTP sessions belong to the loop that created them.
    The graph calls the guards from different threads (the CLI, FastAPI's thread pool),
    and NeMo's sync check() refuses to run inside a running loop. One private loop in a
    daemon thread, that every call is sent to, avoids both problems.
    """

    def __init__(self, rails, timeout: float = 20.0):
        self.rails, self.timeout = rails, timeout
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="nemo").start()
        atexit.register(self.close)

    @classmethod
    def from_settings(cls, settings) -> "NemoRails":
        from nemoguardrails import Guardrails

        key = (
            settings.openrouter_api_key.get_secret_value()
            if settings.openrouter_api_key
            else None
        )
        return cls(Guardrails(load_config(model=settings.llm_model, api_key=key)))

    @classmethod
    def with_llm(cls, llm: BaseChatModel) -> "NemoRails":
        """Any LangChain chat model (the tests' fakes). That needs NeMo's classic engine:
        the new one (IORails) only runs the models it configures itself."""
        from nemoguardrails import Guardrails
        from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter

        config = load_config()
        # The model passed in replaces the config's "main" model (NeMo warns otherwise)
        config = config.model_copy(update={"models": [m for m in config.models
                                                      if m.type != "main"]})
        return cls(Guardrails(config, llm=LangChainLLMAdapter(llm), use_iorails=False))

    def check(self, messages: list[dict], output: bool = False) -> tuple[bool, str]:
        """(blocked, which rail). Raises when NeMo or the model fails: callers decide."""
        rail_types = None
        if output:
            from nemoguardrails.rails.llm.options import RailType

            rail_types = [RailType.OUTPUT]
        result = asyncio.run_coroutine_threadsafe(
            self.rails.check_async(messages, rail_types=rail_types), self.loop
        ).result(self.timeout)
        blocked = str(getattr(result.status, "value", result.status)).lower() == "blocked"
        return blocked, result.rail or ""

    def close(self) -> None:
        """Stop NeMo's workers (its new engine runs a queue of tasks on our loop)."""
        shutdown = getattr(self.rails, "shutdown", None)
        if self.loop.is_running():
            if shutdown is not None:
                with contextlib.suppress(Exception):  # closing: nothing left to protect
                    asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(self.timeout)
            self.loop.call_soon_threadsafe(self.loop.stop)


class NemoInputGuard:
    """Same interface as InputGuard: check(question) → GuardResult.

    rules_first: run our free rules before NeMo (the app's INPUT_GUARD=nemo). False runs
    NeMo alone: `evals.attacks --guard nemo-only` measures the framework by itself.
    """

    def __init__(self, nemo: NemoRails, *, rules_first: bool = True):
        self.nemo, self.rules_first = nemo, rules_first

    @classmethod
    def from_settings(cls, settings, *, rules_first: bool = True) -> "NemoInputGuard":
        return cls(NemoRails.from_settings(settings), rules_first=rules_first)

    def close(self) -> None:
        self.nemo.close()

    def check(self, question: str) -> GuardResult:
        if self.rules_first:
            findings = find_injection(question)
            if findings:
                found = "; ".join(f'{f.kind}: "{f.text}"' for f in findings)
                return GuardResult("injection", found, "rules")
        try:
            blocked, rail = self.nemo.check([{"role": "user", "content": question}])
        except Exception as exc:  # noqa: BLE001 - any failure: fail OPEN, like Section 14
            # The rules already ran, and the output guard checks the answer. Failing closed
            # would refuse every question whenever NeMo or the model is down.
            return GuardResult(reason=f"NeMo failed ({type(exc).__name__}): allowed", by="nemo")
        if blocked:
            return GuardResult("policy", f"NeMo rail: {rail}", "nemo")
        return GuardResult(reason="NeMo: passed", by="nemo")


class NemoOutputGuard:
    """Same interface as OutputGuard: check(state) → the update to the graph state.

    Our output guard runs first (free and exact: redaction, links, grounding), then NeMo's
    "self check output" reads the cleaned answer. If NeMo blocks it, the answer is
    withheld. A streamed answer has already been shown by then: like GROUNDING_CHECK=block,
    a blocking check belongs with stream=false.
    """

    def __init__(self, nemo: NemoRails, base=None):
        self.nemo, self.base = nemo, base  # base: Section 14's OutputGuard, or None

    def preview(self, text: str) -> str:
        return self.base.preview(text) if self.base else text

    def check(self, state: dict) -> dict:
        update = self.base.check(state) if self.base else {"warnings": []}
        answer = update.get("answer", state.get("answer", ""))
        warnings, actions = list(update.get("warnings", [])), list(update.get("actions", []))
        if not answer or state.get("route") == "blocked":
            return update
        try:
            blocked, rail = self.nemo.check(
                [{"role": "user", "content": state.get("question", "")},
                 {"role": "assistant", "content": answer}], output=True)
        except Exception as exc:  # noqa: BLE001 - fail OPEN: our guard already ran
            warnings.append(f"NeMo output check failed ({type(exc).__name__}): not checked")
            return {**update, "warnings": warnings}
        if blocked:
            note = f"answer withheld by NeMo ({rail})"
            warnings.append(note)
            actions.append(f"guard → {note}")
            return {**update, "answer": WITHHELD, "answerable": False, "citations": [],
                    "warnings": warnings, "actions": actions}
        actions.append("guard → NeMo output check: passed")
        return {**update, "warnings": warnings, "actions": actions}
