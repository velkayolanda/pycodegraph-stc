"""Module discovery - walk directories and build module names."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Directories to ignore during discovery
IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "*.egg-info",
    ".eggs",
    "node_modules",
}


@dataclass
class ModuleInfo:
    """Information about a discovered Python module."""

    module_name: str  # dotted module name, e.g. "app.models"
    file_path: Path  # absolute path to the .py file
    relative_path: str  # path relative to source root


def discover_modules(source_dir: Path | str) -> list[ModuleInfo]:
    """Recursively discover Python modules in a directory tree.

    Parameters
    ----------
    source_dir : Path | str
        Root directory to scan for Python files

    Returns
    -------
    list[ModuleInfo]
        List of discovered modules with their names and paths
    """
    source_root = Path(source_dir).resolve()
    if not source_root.is_dir():
        raise ValueError(f"Source directory does not exist: {source_root}")

    modules: list[ModuleInfo] = []

    for root, dirs, files in os.walk(source_root):
        # Remove ignored directories from the walk in-place
        dirs[:] = [d for d in dirs if not _should_ignore_dir(d)]

        root_path = Path(root)

        # Find all .py files in this directory
        for filename in files:
            if not filename.endswith(".py"):
                continue

            file_path = root_path / filename
            relative_path = file_path.relative_to(source_root)

            # Build dotted module name
            module_name = _path_to_module_name(relative_path)

            modules.append(
                ModuleInfo(
                    module_name=module_name,
                    file_path=file_path,
                    relative_path=str(relative_path),
                )
            )

    return sorted(modules, key=lambda m: m.module_name)


def _should_ignore_dir(dirname: str) -> bool:
    """Check if a directory should be ignored during discovery.

    Parameters
    ----------
    dirname : str
        Name of the directory (not full path)

    Returns
    -------
    bool
        True if the directory should be ignored
    """
    # Check exact matches
    if dirname in IGNORED_DIRS:
        return True

    # Check if it starts with a dot (hidden directories)
    return bool(dirname.startswith("."))


def _path_to_module_name(relative_path: Path) -> str:
    """Convert a relative file path to a dotted module name.

    Parameters
    ----------
    relative_path : Path
        Path relative to the source root

    Returns
    -------
    str
        Dotted module name, e.g. "app.models" for "app/models.py"

    Examples
    --------
    >>> _path_to_module_name(Path("app/models.py"))
    'app.models'
    >>> _path_to_module_name(Path("app/__init__.py"))
    'app'
    >>> _path_to_module_name(Path("utils.py"))
    'utils'
    """
    parts = list(relative_path.parts)

    # Remove .py extension from the last part
    if parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]

    # If the last part is __init__, remove it (it represents the package itself)
    if parts[-1] == "__init__":
        parts = parts[:-1]

    # If we removed __init__ and have no parts left, this is a top-level __init__.py
    # We'll use the directory name or return empty string for edge case
    if not parts:
        return ""

    # Join with dots to create module name
    return ".".join(parts)
