"""LMStudio provider implementation (local models via LMStudio server)."""

from __future__ import annotations

import json
import logging
import os

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

from pycodegraph.annotator.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class LMStudioProvider(LLMProvider):
    """LMStudio provider for local LLM models.

    LMStudio provides an OpenAI-compatible API for running local models.
    Default endpoint: http://localhost:1234/v1/chat/completions
    """

    def __init__(
        self,
        model: str = "local-model",
        temperature: float = 0.0,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Initialize LMStudio provider.

        Parameters
        ----------
        model : str
            Model name (default: "local-model")
        temperature : float
            Temperature for generation (default: 0.0)
        base_url : str | None
            Base URL for LMStudio server (default: http://localhost:1234)
            Can also be set via LMSTUDIO_BASE_URL environment variable
        timeout : float
            Request timeout in seconds (default: 60.0)
        """
        if httpx is None:
            raise ImportError(
                "httpx is required for LMStudio provider. "
                "Install with: pip install httpx"
            )

        super().__init__(model, temperature)

        self.base_url = base_url or os.getenv(
            "LMSTUDIO_BASE_URL", "http://localhost:1234"
        )
        self.timeout = timeout

        # LMStudio uses OpenAI-compatible API
        self.api_url = f"{self.base_url}/v1/chat/completions"

        logger.info(f"LMStudio provider initialized with base URL: {self.base_url}")

    def generate_summary(self, prompt: str, context: str) -> str:
        """Generate a summary using LMStudio's local model.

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
            If the API call fails or returns invalid response
        """
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": context},
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 500,  # Increased for models that generate reasoning content
            # Note: LMStudio may not support response_format, so we omit it
            # and rely on the prompt to request JSON format
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.api_url, json=payload)
                response.raise_for_status()

                result = response.json()

                # Extract the content from OpenAI-compatible response
                message = result["choices"][0]["message"]
                content = message.get("content", "")

                # Some models (like Qwen) may use reasoning_content instead
                if not content and "reasoning_content" in message:
                    content = message["reasoning_content"]

                # Parse JSON response
                # Try to extract JSON from the content (it might be embedded in text)
                try:
                    # First, try parsing the whole content as JSON
                    summary_data = json.loads(content)
                    if "summary" in summary_data:
                        return summary_data["summary"]
                except json.JSONDecodeError:
                    # If that fails, try to find JSON within the text
                    import re
                    json_match = re.search(r'\{["\']summary["\']\s*:\s*["\'](.+?)["\']\s*\}', content, re.DOTALL)
                    if json_match:
                        try:
                            summary_data = json.loads(json_match.group(0))
                            if "summary" in summary_data:
                                return summary_data["summary"]
                        except json.JSONDecodeError:
                            pass

                # If we still haven't found a summary, log and return the content
                logger.warning(
                    f"Could not extract JSON summary from response. "
                    f"Using raw content (truncated to 200 chars): {content[:200]}..."
                )
                return content[:200] if len(content) > 200 else content

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error from LMStudio: {e.response.status_code}")
            logger.error(f"Response: {e.response.text}")
            raise Exception(
                f"LMStudio API error: {e.response.status_code}"
            ) from e
        except httpx.RequestError as e:
            logger.error(f"Request error when calling LMStudio: {e}")
            raise Exception(
                f"Failed to connect to LMStudio at {self.api_url}"
            ) from e
        except Exception as e:
            logger.error(f"Unexpected error in LMStudio provider: {e}")
            raise
