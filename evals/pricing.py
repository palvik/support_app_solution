"""List prices used to estimate cost, in USD per million tokens. Check them before you rely on them:
prices change, and your account may have discounts. Unknown models get no estimate, not zero.

Source: third-party price trackers citing OpenAI's pricing page (developers.openai.com/api/docs/pricing),
read on 2026-10-30. Confirm against that page before quoting a cost.
"""

PRICES_PER_MILLION = {
    'gpt-5-mini': {'input': 0.25, 'output': 2.00},
    'gpt-5-nano': {'input': 0.05, 'output': 0.40},
}


def estimate_cost(model_served: str | None, tokens: dict | None) -> float | None:
    """Estimated USD for one run; None when the model's price or the token counts are unknown."""
    if not model_served or not tokens:
        return None
    name = model_served.split(':')[-1]
    price = next((p for key, p in PRICES_PER_MILLION.items() if name == key or name.startswith(key + '-2')), None)
    if price is None:
        return None
    return (tokens['input'] * price['input'] + tokens['output'] * price['output']) / 1_000_000
