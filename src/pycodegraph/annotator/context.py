"""Context builder - prepares per-entity context for LLM."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

from pycodegraph.model import ClassDef, FunctionDef, Module


def extract_source_slice(file_path: Path, start_line: int, end_line: int) -> str:
    """Extract a slice of source code from a file.

    Parameters
    ----------
    file_path : Path
        Path to the source file
    start_line : int
        Starting line number (1-indexed)
    end_line : int
        Ending line number (1-indexed)

    Returns
    -------
    str
        Source code slice
    """
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
        # Lines are 1-indexed, so we subtract 1
        return "\n".join(lines[start_line - 1 : end_line])
    except Exception:
        return ""


def extract_docstring(source_code: str) -> str | None:
    """Extract docstring from source code.

    Parameters
    ----------
    source_code : str
        Source code of a function or class

    Returns
    -------
    str | None
        Extracted docstring, or None if not found
    """
    try:
        # Methods are indented inside their class, which ast.parse rejects
        tree = ast.parse(textwrap.dedent(source_code))
        # Get the first statement if it's a string (docstring)
        if tree.body and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node = tree.body[0]
            docstring = ast.get_docstring(node)
            return docstring
    except Exception:
        return None
    return None


def build_signature(func: FunctionDef) -> str:
    """Build a function signature string.

    Parameters
    ----------
    func : FunctionDef
        Function definition

    Returns
    -------
    str
        Function signature
    """
    parts = []

    if func.is_async:
        parts.append("async")

    parts.append("def")
    parts.append(func.name)

    # Build argument list
    args_str = ", ".join(
        f"{arg.name}: {arg.type_hint}" if arg.type_hint else arg.name
        for arg in func.args
    )
    parts.append(f"({args_str})")

    if func.return_type:
        parts.append(f"-> {func.return_type}")

    return " ".join(parts) + ":"


def build_class_signature(cls: ClassDef) -> str:
    """Build a class signature string.

    Parameters
    ----------
    cls : ClassDef
        Class definition

    Returns
    -------
    str
        Class signature
    """
    if cls.bases:
        bases_str = ", ".join(b.raw for b in cls.bases)
        return f"class {cls.name}({bases_str}):"
    else:
        return f"class {cls.name}:"


def get_entity_source(
    entity_id: str, module: Module, source_root: Path
) -> tuple[str, str | None, str | None]:
    """Get source code, signature, and docstring for an entity.

    Parameters
    ----------
    entity_id : str
        Fully qualified entity ID
    module : Module
        Module containing the entity
    source_root : Path
        Root directory of the project

    Returns
    -------
    tuple[str, str | None, str | None]
        (entity_type, signature, source_code)
    """
    file_path = source_root / module.file

    # Check if it's a class
    for cls in module.classes:
        if cls.id == entity_id:
            source = extract_source_slice(file_path, cls.line, cls.end_line)
            signature = build_class_signature(cls)
            return ("class", signature, source)

        # Check if it's a method
        for method in cls.methods:
            if method.id == entity_id:
                source = extract_source_slice(
                    file_path, method.line, method.end_line
                )
                signature = build_signature(method)
                return ("method", signature, source)

    # Check if it's a module-level function
    for func in module.functions:
        if func.id == entity_id:
            source = extract_source_slice(file_path, func.line, func.end_line)
            signature = build_signature(func)
            return ("function", signature, source)

    return ("unknown", None, None)
