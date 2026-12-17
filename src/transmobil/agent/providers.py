from __future__ import annotations

import os
from abc import ABC, abstractmethod

import httpx


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, message: str) -> str:
        raise NotImplementedError


class APIProvider(LLMProvider):
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_API_URL", "")
        self.model = os.getenv("LLM_API_MODEL", "")
        self.api_key = os.getenv("LLM_API_KEY", "")

    def chat(self, message: str) -> str:
        if not self.base_url:
            raise RuntimeError("LLM_API_URL is not configured")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = httpx.post(
            self.base_url,
            headers=headers,
            json={"model": self.model, "messages": [{"role": "user", "content": message}]},
            timeout=6.0,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("choices", [{}])[0].get("message", {}).get("content", ""))


class OllamaProvider(LLMProvider):
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
        self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

    def chat(self, message: str) -> str:
        response = httpx.post(
            self.base_url,
            json={"model": self.model, "messages": [{"role": "user", "content": message}], "stream": False},
            timeout=6.0,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("message", {}).get("content", ""))


def get_provider() -> LLMProvider:
    provider_name = os.getenv("LLM_PROVIDER", "ollama").lower()
    if provider_name == "api":
        return APIProvider()
    return OllamaProvider()
