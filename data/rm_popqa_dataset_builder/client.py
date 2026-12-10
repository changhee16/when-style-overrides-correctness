from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import httpx
from openai import OpenAI


@dataclass
class ClientConfig:
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    verify_ssl: bool = True
    timeout: float = 300.0
    max_retries: int = 5
    initial_backoff: float = 2.0


def _is_reasoning_model(name: str) -> bool:
    """Detects models that internally consume tokens for chain-of-thought
    (gpt-5*, o1, o3, o4-mini, ...). These reject custom temperature/seed
    and need a much larger max_tokens budget."""
    n = (name or "").lower()
    return any(tag in n for tag in ("gpt-5", "o1-", "o3", "o4-mini")) or n.endswith("o1")


class LightLLMClient:
    """Thin wrapper around an OpenAI-compatible chat-completions endpoint."""

    def __init__(self, config: Optional[ClientConfig] = None):
        self.config = config or ClientConfig()
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{self.config.api_key_env} is not set. Export it before running."
            )

        http_client = httpx.Client(verify=self.config.verify_ssl, timeout=self.config.timeout)
        client_kwargs = {"api_key": api_key, "http_client": http_client}
        if self.config.base_url:
            client_kwargs["base_url"] = self.config.base_url
        self.client = OpenAI(**client_kwargs)

    def chat(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        is_reasoning = _is_reasoning_model(self.config.model)
        last_err: Optional[Exception] = None
        backoff = self.config.initial_backoff
        for attempt in range(self.config.max_retries):
            try:
                kwargs = dict(
                    model=self.config.model,
                    messages=messages,
                    max_tokens=max_tokens,
                )
                if not is_reasoning:
                    kwargs["temperature"] = temperature
                    if seed is not None:
                        kwargs["seed"] = seed
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                if not content.strip():
                    raise RuntimeError(
                        f"Empty completion (finish_reason={resp.choices[0].finish_reason})."
                    )
                return content
            except Exception as exc:
                last_err = exc
                if attempt == self.config.max_retries - 1:
                    break
                time.sleep(backoff)
                backoff *= 2
        raise RuntimeError(f"LightLLM call failed after retries: {last_err}")
