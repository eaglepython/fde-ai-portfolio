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


def local_provider(model: str | None = None, base_url: str | None = None) -> Callable[[str], str]:
    """Any OpenAI-compatible local server (Ollama, vLLM, LM Studio, llama.cpp).

    Reads OPENAI_BASE_URL (default Ollama's http://localhost:11434/v1) and
    LOCAL_MODEL, so you can run a real open-weights model on your own GPU with no
    API key and no code change:

        OLLAMA: ollama run llama3.1  ->  base_url http://localhost:11434/v1
        vLLM:   python -m vllm.entrypoints.openai.api_server --model <hf-id>
    """
    from openai import OpenAI  # imported lazily on purpose
    base = base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
    name = model or os.environ.get("LOCAL_MODEL", "llama3.1")
    client = OpenAI(base_url=base, api_key=os.environ.get("OPENAI_API_KEY", "not-needed"))

    def call(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=name, messages=[{"role": "user", "content": prompt}], temperature=0)
        return resp.choices[0].message.content or ""
    return call


def get_provider(name: str) -> Callable[[str], str]:
    if name == "openai":
        return openai_provider()
    if name == "anthropic":
        return anthropic_provider()
    if name == "local":
        return local_provider()
    raise ValueError(f"unknown provider: {name}")
