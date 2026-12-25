"""Sequence diagram builder: follows the calls of one entry function into a ``SequenceDiagram``.

Calls are expanded depth first in evaluation order. Calls that share a control-flow ``block_id`` are grouped into
``alt`` / ``opt`` / ``loop`` blocks. Only ``structure.json``, ``calls.json`` and ``annotations.json`` are used.
"""

import difflib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from pycodegraph.model import Call, ControlFlowBlock, TargetCategory
from pycodegraph.renderer.diagram_model import Block, Branch, Item, Message, Note, Participant, SequenceDiagram
from pycodegraph.renderer.loader import RenderInput

ParticipantMode = Literal["class", "module"]

RECURSIVE_NOTE = "...recursive"
_MAX_ARGS = 40
_MAX_CONDITION = 60
_WHITESPACE = re.compile(r"\s+")

# call categories that are drawn only on request
_HIDDEN_BY_DEFAULT = {TargetCategory.builtin: "builtins", TargetCategory.unresolved: "unresolved"}


class UnknownEntryError(ValueError):
    """The requested entry function is not present in ``calls.json``."""


def _shorten(text: str, limit: int) -> str:
    text = _WHITESPACE.sub(" ", text).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _call_label(name: str, args_text: str | None) -> str:
    return f"{name}({_shorten(args_text, _MAX_ARGS) if args_text else ''})"


def resolve_entry(data: RenderInput, entry: str) -> str:
    """Return the function id for ``entry`` (exact id, or an unambiguous dotted suffix such as ``Order.total``).

    Raises ``UnknownEntryError`` with close matches when nothing fits.
    """
    if entry in data.sequences:
        return entry
    suffix_matches = [function_id for function_id in data.sequences if function_id.endswith(f".{entry}")]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    candidates = suffix_matches or difflib.get_close_matches(entry, list(data.sequences), n=5, cutoff=0.4)
    reason = "ambiguous" if suffix_matches else "unknown"
    hint = f" Candidates: {', '.join(candidates)}" if candidates else ""
    raise UnknownEntryError(f"Entry '{entry}' is {reason}.{hint}")


@dataclass
class _Entry:
    """The items produced by one call, tagged with the control-flow stack it occurred in."""

    stack: list[ControlFlowBlock]
    items: list[Item]


class _Builder:
    def __init__(
        self,
        data: RenderInput,
        depth: int,
        participants: ParticipantMode,
        include_builtins: bool,
        include_unresolved: bool,
        summaries: bool,
    ) -> None:
        self.data = data
        self.depth = depth
        self.mode = participants
        self.summaries = summaries
        self.shown = {
            TargetCategory.builtin: include_builtins,
            TargetCategory.unresolved: include_unresolved,
        }
        self.diagram = SequenceDiagram(entry="")
        self._ids: dict[str, str] = {}  # participant key -> alias
        self._short_names = Counter(cls.name for cls in data.classes.values())

    # -- participants ------------------------------------------------------------------------------------------

    def participant(self, key: str, label: str) -> str:
        """Return the alias of a participant, creating it on first use (order of first appearance)."""
        alias = self._ids.get(key)
        if alias is None:
            alias = f"P{len(self._ids)}"
            self._ids[key] = alias
            self.diagram.participants.append(Participant(alias, label))
        return alias

    def class_participant(self, class_id: str) -> str:
        name = self.data.classes[class_id].name
        label = name if self._short_names[name] == 1 else class_id
        return self.participant(f"class:{class_id}", label)

    def module_participant(self, module_name: str) -> str:
        return self.participant(f"module:{module_name}", module_name)

    def owner(self, function_id: str) -> str:
        """Participant that owns a project function or method."""
        class_id = self.data.method_class.get(function_id)
        if class_id is not None and self.mode == "class":
            return self.class_participant(class_id)
        return self.module_participant(self.data.function_module[function_id])

    def class_owner(self, class_id: str) -> str:
        if self.mode == "class":
            return self.class_participant(class_id)
        return self.module_participant(self.data.class_module[class_id])

    def known_ancestor(self, qualified: str) -> str | None:
        """Nearest ancestor of an id (nested functions are not in structure.json) that is a known function."""
        while "." in qualified:
            qualified = qualified.rsplit(".", 1)[0]
            if qualified in self.data.functions:
                return qualified
        return None

    # -- traversal ---------------------------------------------------------------------------------------------

    def build(self, entry_id: str) -> SequenceDiagram:
        self.diagram.entry = entry_id
        self.owner(entry_id)
        self.diagram.items = self.expand(entry_id, 1, [entry_id])
        return self.diagram

    def expand(self, function_id: str, level: int, stack: list[str]) -> list[Item]:
        """Items for the calls inside ``function_id``; its callees are expanded while ``level < depth``."""
        sequence = self.data.sequences.get(function_id)
        if sequence is None:
            return []
        source = self.owner(function_id)
        entries: list[_Entry] = []
        for call in sequence.calls:
            items = self.call_items(call, source, level, stack)
            if items:
                entries.append(_Entry(call.control_flow, items))
        return _assemble(entries, 0)

    def call_items(self, call: Call, source: str, level: int, stack: list[str]) -> list[Item]:
        category = call.category
        if category in self.shown and not self.shown[category]:
            return []

        if category in _HIDDEN_BY_DEFAULT:
            target = self.participant(f"ext:{_HIDDEN_BY_DEFAULT[category]}", _HIDDEN_BY_DEFAULT[category])
            return [Message(source, target, _call_label(call.target, call.args_text))]

        resolved = call.resolved_target
        if resolved is None:
            return []  # attribute call that could not be resolved: indistinguishable from noise

        if category == TargetCategory.class_instantiation and resolved in self.data.classes:
            target = self.class_owner(resolved)
            label = _call_label(self.data.classes[resolved].name, call.args_text)
            callee = self.find_method(resolved, "__init__")
            return self.project_call(source, target, label, callee, resolved, level, stack)

        if resolved in self.data.functions:
            target = self.owner(resolved)
            label = _call_label(self.data.functions[resolved].name, call.args_text)
            return self.project_call(source, target, label, resolved, resolved, level, stack)

        ancestor = self.known_ancestor(resolved)
        if ancestor is not None:  # call of a nested function: draw it on the enclosing function's participant
            target = self.owner(ancestor)
            label = _call_label(resolved.rsplit(".", 1)[-1], call.args_text)
            return [Message(source, target, label)]

        module, _, name = resolved.rpartition(".")
        target = self.module_participant(module) if module else self.participant("ext:other", "external")
        return [Message(source, target, _call_label(name or resolved, call.args_text))]

    def project_call(
        self,
        source: str,
        target: str,
        label: str,
        callee: str | None,
        summary_id: str,
        level: int,
        stack: list[str],
    ) -> list[Item]:
        """Message into project code, optional summary note and the expanded body of ``callee``."""
        items: list[Item] = [Message(source, target, label)]
        if self.summaries:
            summary = self.data.summary(callee) if callee else None
            summary = summary or self.data.summary(summary_id)
            if summary:
                items.append(Note(target, summary))
        if callee is None:
            return items
        if callee in stack:
            items.append(Note(target, RECURSIVE_NOTE))
        elif level < self.depth:
            items.extend(self.expand(callee, level + 1, [*stack, callee]))
        return items

    def find_method(self, class_id: str, name: str, seen: frozenset[str] = frozenset()) -> str | None:
        """Look ``name`` up on a class and then on its (project) bases, depth first."""
        method_id = f"{class_id}.{name}"
        if method_id in self.data.functions:
            return method_id
        module_name = self.data.class_module[class_id]
        for base in self.data.classes[class_id].bases:
            base_id = self.data.resolve_base(base, module_name)
            if base_id is not None and base_id not in seen:
                found = self.find_method(base_id, name, seen | {class_id})
                if found is not None:
                    return found
        return None


# ---------------------------------------------------------------------------
# Control-flow grouping
# ---------------------------------------------------------------------------


def _assemble(entries: list[_Entry], level: int) -> list[Item]:
    """Turn a flat list of calls into items, wrapping runs that share a block at ``level`` into ``Block``s."""
    items: list[Item] = []
    index = 0
    while index < len(entries):
        entry = entries[index]
        if len(entry.stack) <= level:
            items.extend(entry.items)
            index += 1
            continue
        block_id = entry.stack[level].block_id
        end = index
        while end < len(entries) and len(entries[end].stack) > level and entries[end].stack[level].block_id == block_id:
            end += 1
        items.extend(_block(entries[index:end], level))
        index = end
    return items


def _arms(run: list[_Entry], level: int) -> list[tuple[ControlFlowBlock, list[_Entry]]]:
    """Split a run into consecutive arms (calls that share the same branch of the block)."""
    arms: list[tuple[ControlFlowBlock, list[_Entry]]] = []
    for entry in run:
        frame = entry.stack[level]
        if arms and (arms[-1][0].type, arms[-1][0].branch) == (frame.type, frame.branch):
            arms[-1][1].append(entry)
        else:
            arms.append((frame, [entry]))
    return arms


def _arm_label(frame: ControlFlowBlock) -> str:
    condition = _shorten(frame.condition, _MAX_CONDITION) if frame.condition else ""
    match frame.type:
        case "if" | "elif":
            return condition
        case "else":
            return "else"
        case "except":
            return frame.branch or "except"
        case "while":
            return f"while {condition}".strip()
        case "for":
            return f"for {condition}".strip()
        case _:
            return frame.type  # try, finally


def _block(run: list[_Entry], level: int) -> list[Item]:
    arms = _arms(run, level)
    kind = arms[0][0].type
    if kind == "with":
        return _assemble(run, level + 1)
    if kind in ("for", "while"):
        frame, arm_entries = arms[0]
        return [Block("loop", [Branch(_arm_label(frame), _assemble(arm_entries, level + 1))])]
    if len(arms) == 1:
        frame, arm_entries = arms[0]
        if frame.type in ("try", "finally"):
            return _assemble(arm_entries, level + 1)  # plain sequential code, nothing to branch on
        return [Block("opt", [Branch(_arm_label(frame), _assemble(arm_entries, level + 1))])]
    # inside an alt the "else" keyword is emitted for every arm after the first, so an else arm needs no label
    branches = [
        Branch("" if frame.type == "else" else _arm_label(frame), _assemble(arm_entries, level + 1))
        for frame, arm_entries in arms
    ]
    return [Block("alt", branches)]


def build_sequence_diagram(
    data: RenderInput,
    entry: str,
    depth: int = 3,
    participants: ParticipantMode = "class",
    include_builtins: bool = False,
    include_unresolved: bool = False,
    summaries: bool = False,
) -> SequenceDiagram:
    """Build the sequence diagram for ``entry`` (a function id, or an unambiguous dotted suffix of one)."""
    entry_id = resolve_entry(data, entry)
    builder = _Builder(data, depth, participants, include_builtins, include_unresolved, summaries)
    return builder.build(entry_id)
