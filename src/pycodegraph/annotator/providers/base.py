"""Base provider interface."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model: str, temperature: float = 0.0) -> None:
        """Initialize the provider.

        Parameters
        ----------
        model : str
            Model name to use
        temperature : float
            Temperature for generation (default: 0.0 for deterministic output)
        """
        self.model = model
        self.temperature = temperature

    @abstractmethod
    def generate_summary(self, prompt: str, context: str) -> str:
        """Generate a summary using the LLM.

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
            If the API call fails or returns invalid JSON
        """
        pass

    def generate_with_retry(
        self, prompt: str, context: str, max_retries: int = 3, base_delay: float = 1.0
    ) -> str:
        """Generate summary with exponential backoff retry logic.

        Parameters
        ----------
        prompt : str
            System prompt
        context : str
            Context information
        max_retries : int
            Maximum number of retry attempts (default: 3)
        base_delay : float
            Base delay in seconds for exponential backoff (default: 1.0)

        Returns
        -------
        str
            Generated summary

        Raises
        ------
        Exception
            If all retries fail
        """
        last_exception = None

        for attempt in range(max_retries):
            try:
                return self.generate_summary(prompt, context)
            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    delay = base_delay * (2**attempt)
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries} failed: {e}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        f"All {max_retries} attempts failed. Last error: {e}"
                    )

        raise last_exception  # type: ignore
