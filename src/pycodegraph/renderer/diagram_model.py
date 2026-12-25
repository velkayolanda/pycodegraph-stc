"""Format-independent diagram models.

The builders (``class_diagram``, ``sequence_diagram``) turn the JSON data into these dataclasses and hold all the
diagram logic. The emitters (``mermaid``, ``plantuml``) only print them, so a new output format never needs to
touch the builders.
"""

from dataclasses import dataclass, field
from enum import StrEnum

# ---------------------------------------------------------------------------
# Class diagram
# ---------------------------------------------------------------------------


class RelationKind(StrEnum):
    """Kind of relation between two classes."""

    inherits = "inherits"  # source = child, target = base
    composes = "composes"  # source = owner, target = part it instantiates
    associates = "associates"  # source = owner, target = referenced class


@dataclass(frozen=True)
class Param:
    """One method parameter."""

    name: str
    type_hint: str | None = None


@dataclass(frozen=True)
class Member:
    """An attribute (``params is None``) or a method of a class."""

    name: str
    visibility: str = "+"  # "+" public, "#" protected, "-" private
    type_hint: str | None = None  # attribute type, or return type for methods
    params: tuple[Param, ...] | None = None
    is_static: bool = False

    @property
    def is_method(self) -> bool:
        return self.params is not None


@dataclass
class ClassNode:
    """One class in the diagram.

    ``id`` is the fully qualified id (or the raw base text for an external base); ``label`` is the display name.
    """

    id: str
    label: str
    attributes: list[Member] = field(default_factory=list)
    methods: list[Member] = field(default_factory=list)
    note: str | None = None
    external: bool = False  # a base class that is not part of the analyzed project


@dataclass(frozen=True)
class Relation:
    """A relation between two class nodes, referenced by ``ClassNode.id``."""

    kind: RelationKind
    source: str
    target: str
    label: str | None = None


@dataclass
class ClassDiagram:
    """All classes and relations to draw."""

    classes: list[ClassNode] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Sequence diagram
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Participant:
    """A lifeline. ``id`` is a stable key, ``label`` the display name."""

    id: str
    label: str


@dataclass(frozen=True)
class Message:
    """An arrow from one participant to another (``source == target`` for a self call)."""

    source: str
    target: str
    label: str


@dataclass(frozen=True)
class Note:
    """A note attached to one participant (summary or ``...recursive`` marker)."""

    participant: str
    text: str


@dataclass
class Branch:
    """One arm of a block. ``label`` is the condition text (may be empty)."""

    label: str
    items: list["Item"] = field(default_factory=list)


@dataclass
class Block:
    """A combined fragment: ``alt`` (several arms), ``opt`` (one optional arm) or ``loop`` (one arm)."""

    kind: str  # "alt" | "opt" | "loop"
    branches: list[Branch] = field(default_factory=list)


type Item = Message | Note | Block


@dataclass
class SequenceDiagram:
    """Participants in order of first appearance plus the top-level items."""

    entry: str
    participants: list[Participant] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
