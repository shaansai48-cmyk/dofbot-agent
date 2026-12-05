"""
Standalone Cognitive LLM Router for DofbotAgent:
Cloud Gemini structured planning with automatic failover to local GPU Ollama.
Both `google-genai` and `ollama` are optional dependencies so deterministic & MCP
operation works cleanly even in minimal installs.
"""
import threading
from typing import Optional, Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class CognitiveLLMRouter:
    """Routes structured Pydantic generation from Cloud Gemini -> Local Ollama GPU."""

    def __init__(
        self,
        api_key: str = "",
        gemini_model: str = "gemini-2.5-flash",
        ollama_model: str = "qwen2.5-coder:14b",
    ):
        self.api_key = api_key
        self.gemini_model = gemini_model
        self.ollama_model = ollama_model
        self._client = None
        self._client_lock = threading.Lock()

    def _get_genai_client(self):
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not configured")
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from google import genai  # optional dependency

                    self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        schema: Type[T],
        temperature: float = 0.1,
    ) -> tuple[T, str, str]:
        """Generate & validate a strict Pydantic model `schema`, failing over to Ollama."""
        cloud_err: Optional[Exception] = None
        if self.api_key:
            try:
                from google.genai import types  # optional dependency

                client = self._get_genai_client()
                resp = client.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=temperature,
                    ),
                )
                return schema.model_validate_json(resp.text), self.gemini_model, "OK"
            except Exception as e:
                cloud_err = e

        import ollama  # optional dependency

        local_resp = ollama.chat(
            model=self.ollama_model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            format=schema.model_json_schema(),
            options={"temperature": temperature},
        )
        parsed = schema.model_validate_json(local_resp["message"]["content"])
        reason = f"FALLBACK_OLLAMA ({type(cloud_err).__name__})" if cloud_err else "LOCAL_OLLAMA"
        return parsed, self.ollama_model, reason
