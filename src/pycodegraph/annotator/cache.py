"""SHA-256 keyed local cache for LLM responses."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class AnnotationCache:
    """Disk-based cache for LLM-generated summaries using SHA-256 keys."""

    def __init__(self, cache_dir: Path | str = ".pycodegraph_cache") -> None:
        """Initialize the cache.

        Parameters
        ----------
        cache_dir : Path | str
            Directory for cache storage (default: .pycodegraph_cache)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Cache initialized at: {self.cache_dir}")

    def _compute_cache_key(
        self,
        entity_id: str,
        source_code: str,
        prompt_version: str,
        model: str,
        callees: list[str] | None = None,
    ) -> str:
        """Compute SHA-256 cache key for an entity.

        Parameters
        ----------
        entity_id : str
            Entity identifier
        source_code : str
            Source code of the entity
        prompt_version : str
            Version of the prompt template
        model : str
            LLM model name
        callees : list[str] | None
            List of callee IDs

        Returns
        -------
        str
            Hexadecimal SHA-256 hash
        """
        # Combine all inputs that should invalidate the cache
        cache_input = {
            "entity_id": entity_id,
            "source": source_code,
            "prompt_version": prompt_version,
            "model": model,
            "callees": sorted(callees) if callees else [],
        }

        # Serialize to JSON for consistent hashing
        cache_str = json.dumps(cache_input, sort_keys=True)

        # Compute SHA-256 hash
        return hashlib.sha256(cache_str.encode("utf-8")).hexdigest()

    def get(
        self,
        entity_id: str,
        source_code: str,
        prompt_version: str,
        model: str,
        callees: list[str] | None = None,
    ) -> tuple[str, str] | None:
        """Retrieve a cached summary.

        Parameters
        ----------
        entity_id : str
            Entity identifier
        source_code : str
            Source code of the entity
        prompt_version : str
            Prompt version
        model : str
            Model name
        callees : list[str] | None
            List of callee IDs

        Returns
        -------
        tuple[str, str] | None
            (summary, cache_hash) if found, None otherwise
        """
        cache_key = self._compute_cache_key(
            entity_id, source_code, prompt_version, model, callees
        )
        cache_file = self.cache_dir / f"{cache_key}.json"

        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                logger.debug(f"Cache hit for {entity_id}")
                return (data["summary"], cache_key)
            except Exception as e:
                logger.warning(f"Failed to read cache file {cache_file}: {e}")
                return None

        logger.debug(f"Cache miss for {entity_id}")
        return None

    def set(
        self,
        entity_id: str,
        source_code: str,
        prompt_version: str,
        model: str,
        summary: str,
        callees: list[str] | None = None,
    ) -> str:
        """Store a summary in the cache.

        Parameters
        ----------
        entity_id : str
            Entity identifier
        source_code : str
            Source code
        prompt_version : str
            Prompt version
        model : str
            Model name
        summary : str
            Generated summary
        callees : list[str] | None
            List of callee IDs

        Returns
        -------
        str
            Cache key (hash)
        """
        cache_key = self._compute_cache_key(
            entity_id, source_code, prompt_version, model, callees
        )
        cache_file = self.cache_dir / f"{cache_key}.json"

        data = {
            "entity_id": entity_id,
            "summary": summary,
            "model": model,
            "prompt_version": prompt_version,
        }

        try:
            cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            logger.debug(f"Cached summary for {entity_id}")
        except Exception as e:
            logger.warning(f"Failed to write cache file {cache_file}: {e}")

        return cache_key

    def clear(self) -> None:
        """Clear all cached entries."""
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                cache_file.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete cache file {cache_file}: {e}")

        logger.info("Cache cleared")
