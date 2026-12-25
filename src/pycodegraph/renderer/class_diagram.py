"""Class diagram builder: turns structure.json (plus calls.json and annotations.json) into a ``ClassDiagram``."""

import re
from collections import Counter

from pycodegraph.model import Attribute, ClassDef, FunctionDef, TargetCategory
from pycodegraph.renderer.diagram_model import ClassDiagram, ClassNode, Member, Param, Relation, RelationKind
from pycodegraph.renderer.loader import RenderInput, strip_generics

_BARE_NAME = re.compile(r"[A-Za-z_]\w*$")


def _visibility(name: str) -> str:
    """Visibility marker from the Python naming convention (dunder names are public)."""
    if name.startswith("__") and not name.endswith("__"):
        return "-"
    if name.startswith("_") and not name.startswith("__"):
        return "#"
    return "+"


def _init_arg_hints(data: RenderInput, cls: ClassDef) -> dict[str, str | None]:
    init = data.functions.get(f"{cls.id}.__init__")
    return {arg.name: arg.type_hint for arg in init.args} if init else {}


def _effective_hint(attr: Attribute, init_hints: dict[str, str | None]) -> str | None:
    """Declared type, or the type of the ``__init__`` parameter stored as ``self.x = param``."""
    if attr.type_hint:
        return attr.type_hint
    if attr.value and _BARE_NAME.match(attr.value):
        return init_hints.get(attr.value)
    return None


def _attributes(cls: ClassDef, init_hints: dict[str, str | None]) -> list[Member]:
    members: dict[str, Member] = {}
    for attr in [*cls.class_attributes, *cls.instance_attributes]:
        hint = _effective_hint(attr, init_hints)
        previous = members.get(attr.name)
        if previous is not None and previous.type_hint and not hint:
            continue
        members[attr.name] = Member(name=attr.name, visibility=_visibility(attr.name), type_hint=hint)
    return list(members.values())


def _method(func: FunctionDef) -> Member:
    decorators = {d.strip() for d in func.decorators}
    is_static = "staticmethod" in decorators or "classmethod" in decorators
    args = func.args
    if "staticmethod" not in decorators and args and args[0].name in ("self", "cls"):
        args = args[1:]
    return Member(
        name=func.name,
        visibility=_visibility(func.name),
        type_hint=func.return_type,
        params=tuple(Param(arg.name, arg.type_hint) for arg in args),
        is_static=is_static,
    )


def build_class_diagram(data: RenderInput) -> ClassDiagram:
    """Build the class diagram for every class in the project."""
    diagram = ClassDiagram()
    short_names = Counter(cls.name for cls in data.classes.values())
    externals: dict[str, ClassNode] = {}
    # (kind, source, target) -> attribute names; collected first so duplicates collapse into one relation
    found: dict[tuple[RelationKind, str, str], list[str]] = {}

    for cls in data.classes.values():
        module_name = data.class_module[cls.id]
        init_hints = _init_arg_hints(data, cls)
        diagram.classes.append(
            ClassNode(
                id=cls.id,
                label=cls.name if short_names[cls.name] == 1 else cls.id,
                attributes=_attributes(cls, init_hints),
                methods=[_method(m) for m in cls.methods],
                note=data.summary(cls.id),
            )
        )

        for base in cls.bases:
            base_name = strip_generics(base.raw)
            base_id = data.resolve_base(base, module_name)
            if base_id is not None:
                found.setdefault((RelationKind.inherits, cls.id, base_id), [])
            elif base_name and base_name != "object":
                node = externals.setdefault(
                    base_name, ClassNode(id=f"external:{base_name}", label=base_name, external=True)
                )
                found.setdefault((RelationKind.inherits, cls.id, node.id), [])

        _collect_associations(data, cls, module_name, init_hints, found)

    diagram.classes.extend(externals.values())
    diagram.relations = [
        Relation(kind, source, target, ", ".join(names) or None) for (kind, source, target), names in found.items()
    ]
    return diagram


def _collect_associations(
    data: RenderInput,
    cls: ClassDef,
    module_name: str,
    init_hints: dict[str, str | None],
    found: dict[tuple[RelationKind, str, str], list[str]],
) -> None:
    """Add composition (``self.x = Foo()`` in ``__init__``) and association (type hint) relations of one class."""
    init_calls = data.sequences.get(f"{cls.id}.__init__")
    instantiations = [
        call
        for call in (init_calls.calls if init_calls else [])
        if call.category == TargetCategory.class_instantiation and call.resolved_target in data.classes
    ]

    composed: dict[str, str] = {}  # attribute name -> instantiated class id
    for attr in cls.instance_attributes:
        for call in instantiations:
            if attr.value and attr.value.startswith(f"{call.target}(") and call.resolved_target:
                composed[attr.name] = call.resolved_target
                break
    for name, target in composed.items():
        found.setdefault((RelationKind.composes, cls.id, target), []).append(name)

    for attr in [*cls.class_attributes, *cls.instance_attributes]:
        hint = _effective_hint(attr, init_hints)
        if not hint:
            continue
        for target in data.classes_in_hint(hint, module_name):
            if (RelationKind.composes, cls.id, target) in found:
                continue
            names = found.setdefault((RelationKind.associates, cls.id, target), [])
            if attr.name not in names:
                names.append(attr.name)
