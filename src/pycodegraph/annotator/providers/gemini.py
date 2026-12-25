"""Google Gemini provider implementation (Gemini API over REST)."""

from __future__ import annotations

import json
import logging
import os
import re

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

from pycodegraph.annotator.providers.base import LLMProvider

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"


class GeminiProvider(LLMProvider):
    """Google Gemini provider.

    Calls the ``generateContent`` endpoint of the Gemini API with JSON output enabled. The API key is sent in the
    ``x-goog-api-key`` header so it never ends up in URLs or logs.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Initialize Gemini provider.

        Parameters
        ----------
        model : str
            Model name (default: "gemini-2.5-flash")
        temperature : float
            Temperature for generation (default: 0.0)
        api_key : str | None
            API key. Falls back to the GEMINI_API_KEY, then GOOGLE_API_KEY environment variable.
        base_url : str | None
            Base URL of the Gemini API (default: https://generativelanguage.googleapis.com).
            Can also be set via GEMINI_BASE_URL environment variable.
        timeout : float
            Request timeout in seconds (default: 60.0)
        """
        if httpx is None:
            raise ImportError("httpx is required for Gemini provider. Install with: pip install httpx")

        super().__init__(model, temperature)

        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set the GEMINI_API_KEY environment variable.")

        self.base_url = (base_url or os.getenv("GEMINI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.api_url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"

        logger.info(f"Gemini provider initialized with model: {self.model}")

    def generate_summary(self, prompt: str, context: str) -> str:
        """Generate a summary using the Gemini API.

        Parameters
        ----------
        prompt : str
            System prompt with instructions
        context : str
            Context information (code, signature, etc.)

        Returns
        -------
        str
            Generated summary text

        Raises
        ------
        Exception
            If the API call fails, is blocked, or returns an empty response
        """
        payload = {
            "systemInstruction": {"parts": [{"text": prompt}]},
            "contents": [{"role": "user", "parts": [{"text": context}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
                # Gemini 2.5 models spend part of this budget on thinking tokens
                "maxOutputTokens": 1024,
            },
        }
        headers = {"x-goog-api-key": self.api_key}

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.api_url, json=payload, headers=headers)
                response.raise_for_status()
                result = response.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error from Gemini: {e.response.status_code}")
            logger.error(f"Response: {e.response.text}")
            raise Exception(f"Gemini API error: {e.response.status_code}") from e
        except httpx.RequestError as e:
            logger.error(f"Request error when calling Gemini: {e}")
            raise Exception(f"Failed to connect to Gemini at {self.base_url}") from e

        content = self._extract_text(result)
        return self._parse_summary(content)

    @staticmethod
    def _extract_text(result: dict) -> str:
        """Return the text of the first candidate, or raise when the prompt or answer was blocked or empty."""
        candidates = result.get("candidates") or []
        if not candidates:
            block_reason = (result.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
            raise Exception(f"Gemini returned no answer: {block_reason}")

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        # Skip "thought" parts so only the final answer is used
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        if not text:
            raise Exception(f"Gemini returned an empty answer (finishReason: {candidate.get('finishReason')})")
        return text

    @staticmethod
    def _parse_summary(content: str) -> str:
        """Extract the ``summary`` value from the model's JSON answer."""
        try:
            data = json.loads(content)
            if isinstance(data, dict) and "summary" in data:
                return data["summary"]
        except json.JSONDecodeError:
            # Not pure JSON: look for a JSON object embedded in the text
            match = re.search(r"\{.*?\}", content, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                    if isinstance(data, dict) and "summary" in data:
                        return data["summary"]
                except json.JSONDecodeError:
                    pass

        logger.warning(
            f"Could not extract JSON summary from response. "
            f"Using raw content (truncated to 200 chars): {content[:200]}..."
        )
        return content[:200]
