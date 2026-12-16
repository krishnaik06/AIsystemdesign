"""
Section 15: what a model call costs. Prices are per MILLION tokens, in USD.

    cost = input_tokens × input + cached_tokens × cached + output_tokens × output   (÷ 1M)

Prices change: check https://openai.com/api/pricing and override any of them in .env
without touching the code:

    MODEL_PRICES={"gpt-4o-mini": [0.15, 0.075, 0.60]}       # input, cached input, output

Cached input: OpenAI reuses a prompt PREFIX it has seen in the last minutes (1,024 tokens
or more) and bills it at a discount, automatically. So put what never changes (the
system prompt, the rules) first, and what changes (passages, the question) last.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float  # per 1M input tokens
    cached: float  # per 1M input tokens read from OpenAI's prompt cache
    output: float  # per 1M output tokens

    def cost(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
        fresh = max(input_tokens - cached_tokens, 0)
        return (fresh * self.input + cached_tokens * self.cached
                + output_tokens * self.output) / 1_000_000


# Checked December 2026. A dated model name ("gpt-4o-mini-2024-07-18") matches its prefix.
PRICES: dict[str, Price] = {
    "gpt-4o-mini": Price(0.15, 0.075, 0.60),
    "gpt-4o": Price(2.50, 1.25, 10.00),
    "gpt-4.1-nano": Price(0.10, 0.025, 0.40),
    "gpt-4.1-mini": Price(0.40, 0.10, 1.60),
    "gpt-4.1": Price(2.00, 0.50, 8.00),
    "text-embedding-3-small": Price(0.02, 0.02, 0.0),
    "text-embedding-3-large": Price(0.13, 0.13, 0.0),
}


def price_table(overrides: dict[str, list[float]] | None = None) -> dict[str, Price]:
    """The built-in prices, with MODEL_PRICES from the settings on top."""
    table = dict(PRICES)
    for model, (inp, cached, out) in (overrides or {}).items():
        table[model] = Price(inp, cached, out)
    return table


def price_of(model: str, table: dict[str, Price] | None = None) -> Price | None:
    """The price of `model`: an exact match, else the LONGEST matching prefix
    ("gpt-4o-mini-2024-07-18" → gpt-4o-mini, not gpt-4o). None: unknown model."""
    table = table or PRICES
    if model in table:
        return table[model]
    matches = [name for name in table if model.startswith(name)]
    return table[max(matches, key=len)] if matches else None
