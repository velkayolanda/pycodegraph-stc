"""Shared Pydantic models — source of truth for JSON schemas."""

from enum import StrEnum

from pydantic import BaseModel, Field, RootModel

# ---------------------------------------------------------------------------
# Structure models  (structure.json)
# ---------------------------------------------------------------------------


class Arg(BaseModel):
    """A single function/method parameter."""

    name: str
    type_hint: str | None = None
    default: str | None = None  # source-text repr of the default value


class FunctionDef(BaseModel):
    """A module-level function or a class method."""

    name: str
    id: str  # fully qualified, e.g. "app.models.OrderProcessor.process"
    args: list[Arg] = Field(default_factory=list)
    return_type: str | None = None
    decorators: list[str] = Field(default_factory=list)
    is_async: bool = False
    line: int
    end_line: int


class Attribute(BaseModel):
    """A class-level or instance attribute."""

    name: str
    type_hint: str | None = None
    value: str | None = None  # source-text repr
    line: int


class BaseRef(BaseModel):
    """A reference to a base class.

    When the base can be resolved to a fully qualified id, ``resolved`` is True
    and ``resolved_id`` is set.  Otherwise only ``raw`` is populated and
    ``resolved`` is False.
    """

    raw: str  # the text as it appears in the source, e.g. "dict" or "Generic[T]"
    resolved_id: str | None = None  # qualified id when resolvable
    resolved: bool = True


class ClassDef(BaseModel):
    """A class definition."""

    name: str
    id: str  # fully qualified
    bases: list[BaseRef] = Field(default_factory=list)
    decorators: list[str] = Field(default_factory=list)
    class_attributes: list[Attribute] = Field(default_factory=list)
    instance_attributes: list[Attribute] = Field(default_factory=list)
    methods: list[FunctionDef] = Field(default_factory=list)
    line: int
    end_line: int


class Import(BaseModel):
    """One imported name (one entry per name, not per statement).

    Examples
    --------
    ``import os``               → module="os",      name=None,   alias=None
    ``import os as operating``  → module="os",      name=None,   alias="operating"
    ``from os import path``     → module="os",      name="path", alias=None
    ``from os import path as p``→ module="os",      name="path", alias="p"
    ``from . import utils``     → module="",        name="utils",is_relative=True, relative_level=1
    ``from ..utils import h``   → module="utils",   name="h",    is_relative=True, relative_level=2
    """

    module: str
    name: str | None = None  # None for bare ``import x`` statements
    alias: str | None = None
    is_relative: bool = False
    relative_level: int = 0
    line: int


class GlobalVar(BaseModel):
    """A module-level variable or constant."""

    name: str
    id: str  # fully qualified
    type_hint: str | None = None
    value: str | None = None  # source-text repr
    line: int


class Module(BaseModel):
    """One Python source file, identified by its dotted module name."""

    name: str  # e.g. "app.models"
    file: str  # relative path, e.g. "app/models.py"
    imports: list[Import] = Field(default_factory=list)
    globals: list[GlobalVar] = Field(default_factory=list)
    classes: list[ClassDef] = Field(default_factory=list)
    functions: list[FunctionDef] = Field(default_factory=list)


class Project(BaseModel):
    """Root model for structure.json."""

    root: str  # absolute path to the project root
    modules: list[Module] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Call models  (calls.json)
# ---------------------------------------------------------------------------


class TargetCategory(StrEnum):
    """Classification of a call target."""

    local_function = "local_function"
    self_method = "self_method"
    inherited_method = "inherited_method"
    class_instantiation = "class_instantiation"
    imported_call = "imported_call"
    builtin = "builtin"
    attribute_call = "attribute_call"
    unresolved = "unresolved"


class ControlFlowBlock(BaseModel):
    """One frame of the control-flow stack enclosing a call.

    ``block_id`` is unique within the function and lets the renderer group
    calls that share a block into a single ``alt``/``loop``/``opt`` frame.
    """

    type: str  # "if" | "elif" | "else" | "for" | "while" | "try" | "except" | "finally" | "with"
    block_id: str
    branch: str | None = None   # e.g. "if", "else", "except TypeError"
    condition: str | None = None  # source text of the condition, or None


class Call(BaseModel):
    """One call site inside a function or method."""

    step: int  # evaluation order (1-based, monotonically increasing)
    caller_id: str  # fully qualified id of the enclosing function/method
    target: str  # source text of the call expression
    resolved_target: str | None = None  # fully qualified id when resolved
    category: TargetCategory
    line: int
    control_flow: list[ControlFlowBlock] = Field(default_factory=list)  # outermost first
    args_text: str | None = None  # source text of the argument list


class CallSequence(BaseModel):
    """All calls that occur inside one function or method, in evaluation order."""

    function_id: str  # fully qualified id
    calls: list[Call] = Field(default_factory=list)


class CallsFile(RootModel[list[CallSequence]]):
    """Root model for calls.json (top-level array)."""

    root: list[CallSequence] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Annotation models  (annotations.json)
# ---------------------------------------------------------------------------


class AnnotationEntry(BaseModel):
    """LLM-generated summary for one entity."""

    summary: str
    hash: str  # SHA-256 cache key (see design decision 8)


class Annotations(BaseModel):
    """Root model for annotations.json."""

    model: str  # LLM model name used to generate summaries
    prompt_version: str
    lang: str = "cs"
    entries: dict[str, AnnotationEntry] = Field(default_factory=dict)
