"""Optional model-provider adapters.

Each returns a ``prompt -> text`` callable for use with ``LLMAgent`` / ``LLMJudge``.
SDKs and API keys are only touched when you actually call these, so the rest of
the harness runs with no provider installed.
"""
from __future__ import annotations

import os
from typing import Callable


def openai_provider(model: str = "gpt-4o-mini") -> Callable[[str], str]:
    from openai import OpenAI  # imported lazily on purpose
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def call(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], temperature=0)
        return resp.choices[0].message.content or ""
    return call


def anthropic_provider(model: str = "claude-3-5-haiku-latest") -> Callable[[str], str]:
    import anthropic  # imported lazily on purpose
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def call(prompt: str) -> str:
        resp = client.messages.create(
            model=model, max_tokens=256, messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return call


def get_provider(name: str) -> Callable[[str], str]:
    if name == "openai":
        return openai_provider()
    if name == "anthropic":
        return anthropic_provider()
    raise ValueError(f"unknown provider: {name}")
