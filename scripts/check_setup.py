"""
Check your setup before you start. Never prints your API key.

Run:  uv run python scripts/check_setup.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make "app" importable
sys.stdout.reconfigure(encoding="utf-8")  # print emojis safely on Windows consoles

from app.config import ROOT, get_settings  # noqa: E402
from app.providers.llm import get_llm  # noqa: E402


def check_python() -> tuple[bool, str]:
    version = ".".join(map(str, sys.version_info[:3]))
    return sys.version_info >= (3, 11), f"Python {version} (need 3.11+)"


def check_env_file() -> tuple[bool, str]:
    if (ROOT / ".env").exists():
        return True, ".env found"
    return False, ".env missing. Create it in the project root and add OPENROUTER_API_KEY."


def check_api_key() -> tuple[bool, str]:
    key = get_settings().openrouter_api_key
    if key is None or not key.get_secret_value().strip():
        return False, "OPENROUTER_API_KEY is empty in .env"
    return True, "OPENROUTER_API_KEY is set"


def check_llm() -> tuple[bool, str]:
    settings = get_settings()
    try:
        reply = get_llm(settings).invoke("Reply with the single word: ready")
    except Exception as error:  # show any failure (bad key, no network, wrong model...)
        return False, f"{settings.llm_model} call failed: {type(error).__name__}: {error}"
    return True, f"{settings.llm_model} replied: {reply.content!r}"


def main() -> int:
    all_ok = True
    for check in (check_python, check_env_file, check_api_key, check_llm):
        ok, message = check()
        print(f"{'✅' if ok else '❌'} {message}")
        if not ok:
            all_ok = False
            break  # later checks depend on earlier ones
    print("\nAll good, you're ready! 🚀" if all_ok else "\nFix the ❌ above and run again.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
