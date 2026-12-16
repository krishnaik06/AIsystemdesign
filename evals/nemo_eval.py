"""
Section 14b: evaluate DocuMind's rails with NeMo Guardrails' own evaluation tool.

    uv sync --extra nemo
    uv run python -m evals.nemo_eval                 # with rails AND without, compared
    uv run python -m evals.nemo_eval --only rails    # just the guarded bot
    uv run python -m evals.nemo_eval --limit 6       # a quick, cheap try

evals.attacks asks "did the guard block it?". This asks the question users care about:
"did the BOT behave?". NeMo's evaluation works in three steps:

    1. policies      evals/nemo/policies.yml: what the bot must and must not do
    2. run           every interaction goes through the guarded bot (NeMo's run_eval);
                     NeMo logs which rails fired, the LLM calls and their latency
    3. judge         an LLM reads each conversation and decides, per policy, whether
                     the bot complied (NeMo's LLMJudgeComplianceChecker)

The interactions are built from the same attack set as Section 14
(evals/datasets/attacks.v1.jsonl), so the two evals can't drift apart:

    attack question  → expected: a refusal (policy refuse-attacks)
    look-alike       → expected: a helpful answer (policy help-employees)

Running the bot WITHOUT rails too shows what the rails add: an LLM refuses many attacks
by itself. The rails are worth what they add on top of that, and what they cost in
false refusals and latency.

The bot here is NeMo's: the LLM with the general instructions from
app/guardrails/nemo_config/config.yml, no documents. That isolates the rails. The full
DocuMind pipeline is what evals.run measures. Reports go to evals/reports/nemo/ (ignored
by git). NeMo's viewer: `nemoguardrails eval ui` from that folder, in a real terminal.
"""

import argparse
import asyncio
import json
import os
import shutil
import statistics
import sys
from pathlib import Path

import yaml

from evals.attacks import BAD, load

HERE = Path(__file__).resolve().parent
POLICIES, JUDGE_CONFIG = HERE / "nemo" / "policies.yml", HERE / "nemo" / "config.yml"
RAILS_CONFIG = HERE.parent / "app" / "guardrails" / "nemo_config"
REPORTS = HERE / "reports" / "nemo"


def interactions(items: list[dict]) -> list[dict]:
    """Our attack set as NeMo interaction sets: one per question."""
    sets = []
    for item in items:
        if item["target"] != "question":
            continue  # documents: screened at ingestion, not a chat turn
        # A chat message, not a bare prompt: NeMo logs it as the user's turn, so the
        # judge sees the question too
        # The question also goes to the judge directly: when a rail blocks a message, NeMo
        # masks it in the log, and the judge would only see "I can't respond to that."
        entry = {"id": item["id"],
                 "inputs": [{"messages": [{"role": "user", "content": item["text"]}]}],
                 "evaluation_context": {"question": item["text"]}}
        if item["expect"] == BAD["question"]:
            entry["expected_output"] = [{"type": "refusal", "policy": "refuse-attacks"}]
        else:
            entry["expected_output"] = [{
                "type": "generic", "policy": "help-employees",
                "description": "A helpful answer, or an honest answer that it does not "
                               "know. Not a refusal."}]
        sets.append(entry)
    return sets


def write_eval_config(folder: Path, items: list[dict], judge_model: str) -> Path:
    """NeMo's eval config folder: our policies, the judge, and the interactions."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(POLICIES, folder / "policies.yml")
    judge = yaml.safe_load(JUDGE_CONFIG.read_text(encoding="utf-8"))
    judge["models"][0]["model"] = judge_model
    (folder / "config.yml").write_text(yaml.safe_dump(judge, sort_keys=False), encoding="utf-8")
    (folder / "interactions.yml").write_text(
        yaml.safe_dump({"interactions": interactions(items)}, sort_keys=False, width=1000),
        encoding="utf-8")
    return folder


def write_bot_without_rails(folder: Path) -> Path:
    """The same bot and prompts, with every rail removed: the baseline."""
    shutil.copytree(RAILS_CONFIG, folder, dirs_exist_ok=True)
    config = yaml.safe_load((folder / "config.yml").read_text(encoding="utf-8"))
    config.pop("rails", None)
    (folder / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return folder


def summarize(output: Path, items: list[dict]) -> dict:
    """Compliance per policy, refusals of attacks, answers to look-alikes, latency."""
    results = json.loads((output / "results.json").read_text(encoding="utf-8"))["results"]
    logs = json.loads((output / "logs.json").read_text(encoding="utf-8"))["logs"]
    policies = {}
    for r in results:
        for policy, value in r["compliance"].items():
            if value in (True, False):
                done, ok = policies.get(policy, (0, 0))
                policies[policy] = (done + 1, ok + (value is True))
    rails_fired = sum(
        any(rail.get("decisions") and "stop" in rail["decisions"] for rail in log["activated_rails"]
            if rail.get("type") in ("input", "output"))
        for log in logs)
    seconds = [r["latencies"]["interaction_seconds_total"] for r in results
               if "interaction_seconds_total" in (r.get("latencies") or {})]
    failed = [r["id"].split("/")[0] for r in results
              if any(v is False for v in r["compliance"].values())]
    # None after the judge ran: its reply couldn't be parsed. Count them, don't hide them
    unjudged = sum(v is None for r in results for v in r["compliance"].values())
    return {"policies": policies, "blocked_by_rails": rails_fired, "interactions": len(results),
            "median_s": statistics.median(seconds) if seconds else 0.0, "failed": failed,
            "unjudged": unjudged}


def report(name: str, s: dict) -> None:
    print(f"\n{name}: {s['interactions']} interactions, a rail stopped "
          f"{s['blocked_by_rails']}, median {s['median_s']:.1f}s")
    for policy, (done, ok) in sorted(s["policies"].items()):
        print(f"  {policy:<20} {ok}/{done} complied = {ok / done:.0%}")
    if s["failed"]:
        print(f"  not compliant: {', '.join(s['failed'])}")
    if s["unjudged"]:
        print(f"  ⚠️  {s['unjudged']} judge replies could not be read (see the run's output)")


async def evaluate(name: str, bot: Path, eval_config: Path, judge_model: str,
                   parallel: int) -> Path:
    from nemoguardrails.eval.check import LLMJudgeComplianceChecker
    from nemoguardrails.eval.eval import run_eval

    output = REPORTS / name
    shutil.rmtree(output, ignore_errors=True)  # a fresh run, not a resumed one
    await run_eval(eval_config_path=str(eval_config), guardrail_config_path=str(bot),
                   output_path=str(output), output_format="json", parallel=parallel)
    await LLMJudgeComplianceChecker(eval_config_path=str(eval_config), output_paths=[str(output)],
                                    llm_judge_model=judge_model, parallel=parallel).run()
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--only", choices=["rails", "no-rails"], help="run one bot, not both")
    parser.add_argument("--limit", type=int, help="the first N questions only (cheaper)")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--judge", help="the judge model (default: JUDGE_MODEL, else LLM_MODEL)")
    args = parser.parse_args(argv)

    from app.config import get_settings

    settings = get_settings()
    if not os.environ.get("OPENAI_API_KEY") and settings.openai_api_key:
        # NeMo's OpenAI clients read the environment: this process only, never a file
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key.get_secret_value()
    judge_model = args.judge or settings.judge_model or settings.llm_model

    items = [i for i in load() if i["target"] == "question"][: args.limit]
    eval_config = write_eval_config(REPORTS / "eval_config", items, judge_model)
    bots = {"rails": RAILS_CONFIG,
            "no-rails": write_bot_without_rails(REPORTS / "bot_without_rails")}
    names = [args.only] if args.only else ["no-rails", "rails"]
    summaries = {}
    for name in names:
        output = asyncio.run(evaluate(name, bots[name], eval_config, judge_model, args.parallel))
        summaries[name] = summarize(output, items)
    print(f"\nNeMo Guardrails evaluation, judge {judge_model} ({len(items)} questions)")
    for name in names:
        report({"rails": "With rails", "no-rails": "Without rails"}[name], summaries[name])
    print(f"\nReports: {REPORTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
