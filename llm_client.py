"""
llm_client.py
-------------
A thin, provider-agnostic wrapper so the rest of the app can call
`generate(system_prompt, user_prompt)` without caring whether the
answer is coming from Groq, Gemini, or OpenAI.

Add or swap providers here without touching rag_pipeline.py or app.py.
"""

from __future__ import annotations

import os


class LLMError(RuntimeError):
    """Raised when the language model call fails or is misconfigured."""


class LLMClient:
    SUPPORTED_PROVIDERS = ["Groq", "Gemini", "OpenAI"]

    DEFAULT_MODELS = {
        "Groq": "llama-3.1-8b-instant",
        "Gemini": "gemini-1.5-flash",
        "OpenAI": "gpt-4o-mini",
    }

    def __init__(self, provider: str, api_key: str, model: str | None = None):
        if provider not in self.SUPPORTED_PROVIDERS:
            raise LLMError(f"Unsupported provider: {provider}")
        if not api_key:
            raise LLMError(f"No API key provided for {provider}.")

        self.provider = provider
        self.api_key = api_key
        self.model = model or self.DEFAULT_MODELS[provider]

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        try:
            if self.provider == "Groq":
                return self._call_groq(system_prompt, user_prompt, temperature)
            elif self.provider == "OpenAI":
                return self._call_openai(system_prompt, user_prompt, temperature)
            elif self.provider == "Gemini":
                return self._call_gemini(system_prompt, user_prompt, temperature)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"{self.provider} request failed: {exc}") from exc

        raise LLMError("Unknown provider state.")

    # ------------------------------------------------------------------
    # Provider-specific calls. Groq and OpenAI both speak the OpenAI
    # chat-completions API, just against different base URLs.
    # ------------------------------------------------------------------
    def _call_groq(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url="https://api.groq.com/openai/v1")
        response = client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()

    def _call_openai(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()

    def _call_gemini(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system_prompt,
        )
        response = model.generate_content(
            user_prompt,
            generation_config={"temperature": temperature},
        )
        return response.text.strip()


def get_api_key(provider: str, ui_key: str | None) -> str | None:
    """
    Resolves the API key to use: a key typed into the UI takes priority,
    otherwise fall back to environment variables (loaded from .env).
    """
    if ui_key:
        return ui_key.strip()

    env_var = {
        "Groq": "GROQ_API_KEY",
        "Gemini": "GEMINI_API_KEY",
        "OpenAI": "OPENAI_API_KEY",
    }.get(provider)

    if not env_var:
        return None
    return os.environ.get(env_var)
