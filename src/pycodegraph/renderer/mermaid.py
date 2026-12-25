"""Mermaid emitters and escaping helpers.

The emitters only print the format-independent models from ``diagram_model``; all diagram logic lives in the
builders. Output is plain text and must be written as UTF-8 (Czech diacritics are passed through unchanged).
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

INDENT = "    "

# Characters that end a statement or break parsing. Mermaid decodes ``#<code>;`` entities in every diagram type.
_ENTITIES = str.maketrans(
    {
        "#": "#35;",
        ";": "#59;",
        '"': "#quot;",
        "<": "#lt;",
        ">": "#gt;",
        "{": "#123;",
        "}": "#125;",
        "|": "#124;",
        "\n": " ",
        "\r": " ",
    }
)
_UNION = re.compile(r"\s*\|\s*")


def escape_text(text: str) -> str:
    """Escape free text (labels, notes, messages) so it cannot break the surrounding Mermaid statement."""
    return text.translate(_ENTITIES)


def escape_type(type_hint: str) -> str:
    """Convert a Python type hint to Mermaid's generic syntax: ``list[dict]`` -> ``list~dict~``.

    Quotes of string annotations are dropped and ``X | Y`` is written ``X or Y``.
    """
    text = type_hint.replace("'", "").replace('"', "")
    text = _UNION.sub(" or ", text)
    text = text.replace("[", "~").replace("]", "~")
    return escape_text(text)


def to_id(qualified_id: str) -> str:
    """Turn a qualified id into a Mermaid-safe identifier (``app.models.Order`` -> ``app_models_Order``)."""
    return re.sub(r"\W", "_", qualified_id)


# ---------------------------------------------------------------------------
# Class diagram
# ---------------------------------------------------------------------------


def unique_ids(qualified_ids: list[str]) -> dict[str, str]:
    """Map every qualified id to a safe identifier, disambiguating the rare clash after sanitizing."""
    ids: dict[str, str] = {}
    taken: set[str] = set()
    for qualified in qualified_ids:
        candidate = to_id(qualified)
        suffix = 2
        while candidate in taken:
            candidate = f"{to_id(qualified)}_{suffix}"
            suffix += 1
        taken.add(candidate)
        ids[qualified] = candidate
    return ids


def _member_line(member: Member) -> str:
    if not member.is_method:
        line = f"{member.visibility}{member.name}"
        return f"{line}: {escape_type(member.type_hint)}" if member.type_hint else line
    params = ", ".join(
        f"{param.name}: {escape_type(param.type_hint)}" if param.type_hint else param.name
        for param in member.params or ()
    )
    line = f"{member.visibility}{member.name}({params})"
    if member.is_static:
        line += "$"
    return f"{line} {escape_type(member.type_hint)}" if member.type_hint else line


_RELATION_ARROWS = {
    RelationKind.inherits: "<|--",
    RelationKind.composes: "*--",
    RelationKind.associates: "-->",
}


def _relation_line(relation: Relation, ids: dict[str, str]) -> str:
    source, target = ids[relation.source], ids[relation.target]
    arrow = _RELATION_ARROWS[relation.kind]
    # Mermaid writes inheritance as "Base <|-- Child", the other relations as "Owner arrow Target".
    line = f"{target} {arrow} {source}" if relation.kind is RelationKind.inherits else f"{source} {arrow} {target}"
    return f"{line} : {escape_text(relation.label)}" if relation.label else line


def emit_class(diagram: ClassDiagram) -> str:
    """Render a ``ClassDiagram`` as a Mermaid ``classDiagram``."""
    ids = unique_ids([node.id for node in diagram.classes])
    lines = ["classDiagram"]
    for node in diagram.classes:
        class_id = ids[node.id]
        header = f"class {class_id}" if node.label == class_id else f'class {class_id}["{escape_text(node.label)}"]'
        members = [_member_line(m) for m in node.attributes] + [_member_line(m) for m in node.methods]
        if members:
            lines.append(f"{INDENT}{header} {{")
            lines.extend(f"{INDENT * 2}{member}" for member in members)
            lines.append(f"{INDENT}}}")
        else:
            lines.append(f"{INDENT}{header}")
        if node.note:
            lines.append(f'{INDENT}note for {class_id} "{escape_text(node.note)}"')
    lines.extend(f"{INDENT}{_relation_line(relation, ids)}" for relation in diagram.relations)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Sequence diagram
# ---------------------------------------------------------------------------


def _sequence_lines(items: list[Item], indent: str) -> list[str]:
    lines: list[str] = []
    for item in items:
        match item:
            case Message(source, target, label):
                lines.append(f"{indent}{source}->>{target}: {escape_text(label)}")
            case Note(participant, text):
                lines.append(f"{indent}Note over {participant}: {escape_text(text)}")
            case Block(kind, branches):
                for number, branch in enumerate(branches):
                    keyword = kind if number == 0 else "else"
                    lines.append(f"{indent}{keyword} {escape_text(branch.label)}".rstrip())
                    lines.extend(_sequence_lines(branch.items, indent + INDENT))
                lines.append(f"{indent}end")
    return lines


def emit_sequence(diagram: SequenceDiagram) -> str:
    """Render a ``SequenceDiagram`` as a Mermaid ``sequenceDiagram``."""
    lines = ["sequenceDiagram"]
    lines.extend(f"{INDENT}participant {p.id} as {escape_text(p.label)}" for p in diagram.participants)
    lines.extend(_sequence_lines(diagram.items, INDENT))
    return "\n".join(lines) + "\n"
