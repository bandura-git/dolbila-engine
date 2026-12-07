"""One-shot text answers from Claude with a plain API key (ANTHROPIC_API_KEY).

The engine's talking model is built in agent.py (claude_api); this is the small helper for single lines
written off the call path: the opening sentence, a short reply after a long silence.
"""

from __future__ import annotations

import os

import anthropic as anthropic_sdk

API_BASE_URL = os.getenv("CALLER_ANTHROPIC_BASE_URL", "https://api.anthropic.com")


def no_thinking(model: str) -> dict:
    """Request options that keep a phone reply fast: no long think before the first word."""
    if model.startswith("claude-sonnet-5"):
        return {"thinking": {"type": "between_tools"}}
    return {"thinking": {"type": "disabled"}} if model.startswith("claude-haiku-5") else {}


async def ask(prompt: str, *, model: str, max_tokens: int = 200,
              system: str = "You write short lines for phone calls.") -> str:
    """One short text answer. Raises when ANTHROPIC_API_KEY is missing or the request fails."""
    client = anthropic_sdk.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"], base_url=API_BASE_URL)
    msg = await client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                       messages=[{"role": "user", "content": prompt}], **no_thinking(model))
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
