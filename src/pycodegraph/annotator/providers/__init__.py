"""LLM provider interfaces."""

from pycodegraph.annotator.providers.base import LLMProvider
from pycodegraph.annotator.providers.lmstudio import LMStudioProvider

__all__ = ["LLMProvider", "LMStudioProvider"]
