"""PlantUML emitters and escaping helpers.

Like the Mermaid emitters they only print the format-independent models from ``diagram_model``. Output is plain text
and must be written as UTF-8 (Czech diacritics are passed through unchanged).
"""

import re

from pycodegraph.renderer.diagram_model import (
    Block,
    ClassDiagram,
    Item,
    Member,
    Message,
    Note,
    Relation,
    RelationKind,
    SequenceDiagram,
)
from pycodegraph.renderer.mermaid import unique_ids

INDENT = "    "

# PlantUML renders Creole markup in labels: ``__init__`` would be underlined, ``a--b`` struck through. A doubled
# marker character is therefore escaped with ``~``. Lone markers (``a/b``, ``snake_case``) are left alone.
_CREOLE_RUN = re.compile(r"\*{2,}|/{2,}|_{2,}|-{2,}|~{2,}|\"{2,}")
# A ``<`` that opens something that looks like an HTML-ish tag (``<b>``, ``<color:red>``, ``</i>``, ``<U+221E>``).
_TAG_START = re.compile(r"<(?=[A-Za-z/#$&])")


def escape_text(text: str) -> str:
    """Escape free text (labels, notes, messages) so PlantUML shows it literally on one line."""
    text = text.replace("\r", " ").replace("\n", " ")
    text = _CREOLE_RUN.sub(lambda match: "".join(f"~{char}" for char in match.group()), text)
    text = _TAG_START.sub("~<", text)
    # A literal backslash-n would become a line break, so every backslash is written as a unicode escape. This must
    # run last: the escape itself starts with ``<``.
    return text.replace("\\", "<U+005C>")


def escape_name(text: str) -> str:
    """Escape a display name written inside double quotes (``participant "name" as P0``)."""
    return escape_text(text).replace('"', "'")


def escape_type(type_hint: str) -> str:
    """Escape a Python type hint; quotes of string annotations are dropped, ``[...]`` and ``|`` are kept."""
    return escape_text(type_hint.replace("'", "").replace('"', ""))


# ---------------------------------------------------------------------------
# Class diagram
# ---------------------------------------------------------------------------


def _member_line(member: Member) -> str:
    prefix = "{static} " if member.is_static else ""
    if not member.is_method:
        line = f"{prefix}{member.visibility}{member.name}"
        return f"{line} : {escape_type(member.type_hint)}" if member.type_hint else line
    params = ", ".join(
        f"{param.name}: {escape_type(param.type_hint)}" if param.type_hint else param.name
        for param in member.params or ()
    )
    line = f"{prefix}{member.visibility}{member.name}({params})"
    return f"{line} : {escape_type(member.type_hint)}" if member.type_hint else line


_RELATION_ARROWS = {
    RelationKind.inherits: "<|--",
    RelationKind.composes: "*--",
    RelationKind.associates: "-->",
}


def _relation_line(relation: Relation, ids: dict[str, str]) -> str:
    source, target = ids[relation.source], ids[relation.target]
    arrow = _RELATION_ARROWS[relation.kind]
    # PlantUML writes inheritance as "Base <|-- Child", the other relations as "Owner arrow Target".
    line = f"{target} {arrow} {source}" if relation.kind is RelationKind.inherits else f"{source} {arrow} {target}"
    return f"{line} : {escape_text(relation.label)}" if relation.label else line


def emit_class(diagram: ClassDiagram) -> str:
    """Render a ``ClassDiagram`` as a PlantUML class diagram."""
    ids = unique_ids([node.id for node in diagram.classes])
    lines = ["@startuml"]
    for node in diagram.classes:
        class_id = ids[node.id]
        header = f'class "{escape_name(node.label)}" as {class_id}'
        members = [_member_line(m) for m in node.attributes] + [_member_line(m) for m in node.methods]
        if members:
            lines.append(f"{header} {{")
            lines.extend(f"{INDENT}{member}" for member in members)
            lines.append("}")
        else:
            lines.append(header)
        if node.note:
            lines.append(f"note right of {class_id} : {escape_text(node.note)}")
    lines.extend(_relation_line(relation, ids) for relation in diagram.relations)
    lines.append("@enduml")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Sequence diagram
# ---------------------------------------------------------------------------


def _sequence_lines(items: list[Item], indent: str) -> list[str]:
    lines: list[str] = []
    for item in items:
        match item:
            case Message(source, target, label):
                lines.append(f"{indent}{source} -> {target} : {escape_text(label)}")
            case Note(participant, text):
                lines.append(f"{indent}note over {participant} : {escape_text(text)}")
            case Block(kind, branches):
                for number, branch in enumerate(branches):
                    keyword = kind if number == 0 else "else"
                    lines.append(f"{indent}{keyword} {escape_text(branch.label)}".rstrip())
                    lines.extend(_sequence_lines(branch.items, indent + INDENT))
                lines.append(f"{indent}end")
    return lines


def emit_sequence(diagram: SequenceDiagram) -> str:
    """Render a ``SequenceDiagram`` as a PlantUML sequence diagram."""
    lines = ["@startuml"]
    lines.extend(f'participant "{escape_name(p.label)}" as {p.id}' for p in diagram.participants)
    lines.extend(_sequence_lines(diagram.items, ""))
    lines.append("@enduml")
    return "\n".join(lines) + "\n"
