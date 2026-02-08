from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class ProviderAdapter(ABC):
    @abstractmethod
    def available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def replay_llm_call(self, event: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class OpenAICompatibleAdapter(ProviderAdapter):
    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def available(self) -> bool:
        return bool(self.api_key)

    def replay_llm_call(self, event: Dict[str, Any]) -> Dict[str, Any]:
        if not self.available():
            raise RuntimeError("OPENAI_API_KEY is not set")

        request = event.get("attrs", {}).get("request", {})
        endpoint = str(request.get("endpoint", "chat.completions"))
        if endpoint == "chat.completions":
            path = "/chat/completions"
        elif endpoint.startswith("/"):
            path = endpoint
        else:
            path = f"/{endpoint}"

        payload = {
            "model": request.get("model"),
            "messages": request.get("messages", []),
            "temperature": request.get("temperature"),
            "top_p": request.get("top_p"),
            "max_tokens": request.get("max_tokens"),
        }

        seed = request.get("seed")
        if seed is not None:
            payload["seed"] = seed

        other = request.get("other_params")
        if isinstance(other, dict):
            payload.update(other)

        clean_payload = {k: v for k, v in payload.items() if v is not None}
        body = json.dumps(clean_payload).encode("utf-8")

        req = urllib.request.Request(
            url=f"{self.base_url.rstrip('/')}{path}",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)

        text = ""
        choices = parsed.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict):
                    text = str(msg.get("content") or "")

        return {
            "text": text,
            "choices": parsed.get("choices"),
            "tool_calls": parsed.get("tool_calls"),
            "usage": parsed.get("usage"),
            "raw": parsed,
        }


__all__ = ["ProviderAdapter", "OpenAICompatibleAdapter"]
