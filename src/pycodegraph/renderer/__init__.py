"""Renderer module - generates diagrams from the JSON files.

``load`` -> builders -> format-independent diagram model -> emitter. Adding an output format means adding an
emitter module and one entry in ``EMITTERS``; the builders do not change.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pycodegraph.renderer import mermaid, plantuml
from pycodegraph.renderer.class_diagram import build_class_diagram
from pycodegraph.renderer.diagram_model import ClassDiagram, SequenceDiagram
from pycodegraph.renderer.loader import load
from pycodegraph.renderer.sequence_diagram import ParticipantMode, build_sequence_diagram


@dataclass(frozen=True)
class Emitter:
    """The functions and file extension of one output format."""

    emit_class: Callable[[ClassDiagram], str]
    emit_sequence: Callable[[SequenceDiagram], str]
    extension: str


EMITTERS: dict[str, Emitter] = {
    "mermaid": Emitter(mermaid.emit_class, mermaid.emit_sequence, "mmd"),
    "plantuml": Emitter(plantuml.emit_class, plantuml.emit_sequence, "puml"),
}


@dataclass(frozen=True)
class RenderedDiagram:
    """One rendered diagram: a suggested file name and the diagram text."""

    name: str
    text: str


def render(
    input_dir: str | Path,
    format: str = "mermaid",
    diagram: str = "all",
    entry: str | None = None,
    depth: int = 3,
    participants: ParticipantMode = "class",
    summaries: bool = False,
    include_builtins: bool = False,
    include_unresolved: bool = False,
) -> list[RenderedDiagram]:
    """Render the requested diagrams from the JSON files in ``input_dir``.

    ``diagram`` is ``class``, ``sequence`` or ``all``. The sequence diagram needs ``entry``; with ``all`` and no
    entry only the class diagram is returned. Raises ``FileNotFoundError`` for missing JSON files and
    ``ValueError`` (``UnknownEntryError`` for a bad entry) for invalid arguments.
    """
    if format not in EMITTERS:
        raise ValueError(f"Unknown format '{format}'. Available: {', '.join(EMITTERS)}")
    if diagram == "sequence" and not entry:
        raise ValueError("--entry is required for a sequence diagram")
    emitter = EMITTERS[format]
    data = load(input_dir)

    rendered: list[RenderedDiagram] = []
    if diagram in ("class", "all"):
        rendered.append(RenderedDiagram(f"class.{emitter.extension}", emitter.emit_class(build_class_diagram(data))))
    if diagram in ("sequence", "all") and entry:
        sequence = build_sequence_diagram(
            data,
            entry,
            depth=depth,
            participants=participants,
            include_builtins=include_builtins,
            include_unresolved=include_unresolved,
            summaries=summaries,
        )
        name = f"sequence_{sequence.entry}.{emitter.extension}"
        rendered.append(RenderedDiagram(name, emitter.emit_sequence(sequence)))
    return rendered
