"""Load and index the JSON files for the renderer.

Reads ``structure.json`` and ``calls.json`` (required) and ``annotations.json`` (optional). Never touches ``.py``
files: the renderer works from the JSON alone.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from pycodegraph.model import (
    Annotations,
    BaseRef,
    CallSequence,
    CallsFile,
    ClassDef,
    FunctionDef,
    Import,
    Module,
    Project,
)


@dataclass
class RenderInput:
    """Everything the builders need, with lookup tables built once."""

    project: Project
    calls: CallsFile
    annotations: Annotations | None = None

    modules: dict[str, Module] = field(init=False, default_factory=dict)
    classes: dict[str, ClassDef] = field(init=False, default_factory=dict)
    functions: dict[str, FunctionDef] = field(init=False, default_factory=dict)  # functions and methods
    class_module: dict[str, str] = field(init=False, default_factory=dict)  # class id -> module name
    method_class: dict[str, str] = field(init=False, default_factory=dict)  # method id -> class id
    function_module: dict[str, str] = field(init=False, default_factory=dict)  # function id -> module name
    sequences: dict[str, CallSequence] = field(init=False, default_factory=dict)  # function id -> calls

    def __post_init__(self) -> None:
        for module in self.project.modules:
            self.modules[module.name] = module
            for func in module.functions:
                self.functions[func.id] = func
                self.function_module[func.id] = module.name
            for cls in module.classes:
                self.classes[cls.id] = cls
                self.class_module[cls.id] = module.name
                for method in cls.methods:
                    self.functions[method.id] = method
                    self.method_class[method.id] = cls.id
                    self.function_module[method.id] = module.name
        for sequence in self.calls.root:
            self.sequences[sequence.function_id] = sequence

    def summary(self, entity_id: str) -> str | None:
        """Return the LLM summary for an entity id, or None when there is no annotation."""
        if self.annotations is None:
            return None
        entry = self.annotations.entries.get(entity_id)
        return entry.summary if entry else None

    def resolve_class(self, name: str, module_name: str) -> str | None:
        """Resolve a class name as written in ``module_name`` to a project class id.

        Tries, in order: an already qualified id, a class of the same module, the module's imports (including
        aliases and relative imports) and finally a project-wide unique short name. Returns None for anything else
        (builtins, third-party classes).
        """
        name = name.strip().strip("'\"")
        if not name:
            return None
        if name in self.classes:
            return name

        head, _, tail = name.partition(".")
        suffix = f".{tail}" if tail else ""
        candidates = [f"{module_name}.{name}"]
        module = self.modules.get(module_name)
        if module is not None:
            for imp in module.imports:
                if imp.name is not None:
                    if head == (imp.alias or imp.name):
                        base = _absolute_module(module, imp)
                        candidates.append(f"{base}.{imp.name}{suffix}" if base else f"{imp.name}{suffix}")
                elif imp.alias == head:
                    candidates.append(f"{imp.module}{suffix}")
        for candidate in candidates:
            if candidate in self.classes:
                return candidate

        short = name.rsplit(".", 1)[-1]
        matches = [cls_id for cls_id, cls in self.classes.items() if cls.name == short]
        return matches[0] if len(matches) == 1 else None

    def resolve_base(self, base: BaseRef, module_name: str) -> str | None:
        """Resolve a base class reference to a project class id (None for external or unknown bases)."""
        if base.resolved_id in self.classes:
            return base.resolved_id
        return self.resolve_class(strip_generics(base.raw), module_name)

    def classes_in_hint(self, type_hint: str, module_name: str) -> list[str]:
        """Return the project class ids mentioned in a type hint such as ``list[Repo] | None``, without duplicates."""
        found: list[str] = []
        for token in _IDENTIFIER.findall(type_hint):
            class_id = self.resolve_class(token, module_name)
            if class_id is not None and class_id not in found:
                found.append(class_id)
        return found


_IDENTIFIER = re.compile(r"[A-Za-z_][\w.]*")
_GENERIC_ARGS = re.compile(r"\[.*\]$")


def strip_generics(raw: str) -> str:
    """``Generic[T]`` -> ``Generic``."""
    return _GENERIC_ARGS.sub("", raw.strip())


def _absolute_module(module: Module, imp: Import) -> str:
    """Return the absolute dotted module an import statement refers to."""
    if not imp.is_relative:
        return imp.module
    parts = module.name.split(".")
    if not module.file.replace("\\", "/").endswith("__init__.py"):
        parts = parts[:-1]  # a plain module lives in its parent package
    keep = max(len(parts) - (imp.relative_level - 1), 0)
    return ".".join([*parts[:keep], *([imp.module] if imp.module else [])])


def load(input_dir: str | Path) -> RenderInput:
    """Load the JSON files from ``input_dir``.

    Raises ``FileNotFoundError`` when ``structure.json`` or ``calls.json`` is missing.
    """
    directory = Path(input_dir)
    structure_file = directory / "structure.json"
    calls_file = directory / "calls.json"
    annotations_file = directory / "annotations.json"

    for required in (structure_file, calls_file):
        if not required.exists():
            raise FileNotFoundError(f"{required.name} not found in {directory}")

    project = Project.model_validate_json(structure_file.read_text(encoding="utf-8"))
    calls = CallsFile.model_validate_json(calls_file.read_text(encoding="utf-8"))
    annotations = None
    if annotations_file.exists():
        annotations = Annotations.model_validate_json(annotations_file.read_text(encoding="utf-8"))
    return RenderInput(project=project, calls=calls, annotations=annotations)
