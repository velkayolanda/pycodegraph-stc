"""Tests for the renderer (Stage 3): loader, class diagram, sequence diagram and the render CLI."""

import shutil
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

from pycodegraph.analyzer.calls import analyze_calls
from pycodegraph.analyzer.structure import analyze_structure
from pycodegraph.cli import main
from pycodegraph.model import AnnotationEntry, Annotations
from pycodegraph.renderer import plantuml
from pycodegraph.renderer.class_diagram import build_class_diagram
from pycodegraph.renderer.diagram_model import RelationKind
from pycodegraph.renderer.loader import RenderInput, load
from pycodegraph.renderer.mermaid import emit_class, emit_sequence, escape_text, escape_type, to_id
from pycodegraph.renderer.sequence_diagram import UnknownEntryError, build_sequence_diagram


def make_json(tmp_path: Path, files: dict[str, str], annotations: dict[str, str] | None = None) -> Path:
    """Analyze ``files`` (name -> source) and write the JSON files; return the directory holding them.

    The sources live in ``tmp_path / "src"`` so a test can delete them to prove the renderer never reads them.
    """
    src = tmp_path / "src"
    src.mkdir(parents=True)
    for name, source in files.items():
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir(parents=True)
    project = analyze_structure(src)
    (out / "structure.json").write_text(project.model_dump_json(), encoding="utf-8")
    (out / "calls.json").write_text(analyze_calls(project).model_dump_json(), encoding="utf-8")
    if annotations is not None:
        entries = {key: AnnotationEntry(summary=text, hash="h") for key, text in annotations.items()}
        notes = Annotations(model="fake", prompt_version="1", lang="cs", entries=entries)
        (out / "annotations.json").write_text(notes.model_dump_json(), encoding="utf-8")
    return out


def make_input(tmp_path: Path, files: dict[str, str], annotations: dict[str, str] | None = None) -> RenderInput:
    return load(make_json(tmp_path, files, annotations))


SAMPLE = {
    "m.py": """
        class Base:
            def run(self):
                return 1


        class Child(Base):
            def go(self, x: int) -> str:
                return str(x)


        def helper():
            return Child()
    """
}


class TestLoader:
    def test_indexes_functions_classes_and_owners(self, tmp_path):
        data = make_input(tmp_path, SAMPLE)

        assert set(data.classes) == {"m.Base", "m.Child"}
        assert set(data.functions) == {"m.Base.run", "m.Child.go", "m.helper"}
        assert data.method_class["m.Child.go"] == "m.Child"
        assert data.class_module["m.Child"] == "m"
        assert data.function_module["m.helper"] == "m"
        assert "m.helper" in data.sequences

    def test_works_without_annotations(self, tmp_path):
        data = make_input(tmp_path, SAMPLE)

        assert data.annotations is None
        assert data.summary("m.helper") is None

    def test_reads_annotations_when_present(self, tmp_path):
        data = make_input(tmp_path, SAMPLE, annotations={"m.helper": "Creates a child."})

        assert data.summary("m.helper") == "Creates a child."
        assert data.summary("m.Base.run") is None

    @pytest.mark.parametrize("missing", ["structure.json", "calls.json"])
    def test_missing_required_file_raises(self, tmp_path, missing):
        out = make_json(tmp_path, SAMPLE)
        (out / missing).unlink()

        with pytest.raises(FileNotFoundError, match=missing):
            load(out)

    def test_does_not_need_the_sources(self, tmp_path):
        out = make_json(tmp_path, SAMPLE)
        shutil.rmtree(tmp_path / "src")

        data = load(out)

        assert "m.helper" in data.functions


class TestLoaderResolution:
    FILES = {
        "pkg/__init__.py": "",
        "pkg/other.py": "class Thing:\n    pass\n",
        "pkg/sub/__init__.py": "from ..other import Thing\n",
        "pkg/sub/deep.py": "class Deep:\n    pass\n",
        "pkg/m.py": """
            import pkg.other as po
            from . import other
            from .other import Thing as T


            class Local:
                pass
        """,
    }

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("Local", "pkg.m.Local"),  # same module
            ("T", "pkg.other.Thing"),  # from-import with alias, relative
            ("other.Thing", "pkg.other.Thing"),  # module imported relatively, attribute access
            ("po.Thing", "pkg.other.Thing"),  # aliased bare import
            ("pkg.other.Thing", "pkg.other.Thing"),  # already qualified
            ("'Local'", "pkg.m.Local"),  # string annotation
            ("Deep", "pkg.sub.deep.Deep"),  # unique short name anywhere in the project
            ("int", None),
            ("Missing", None),
        ],
    )
    def test_resolve_class(self, tmp_path, name, expected):
        data = make_input(tmp_path, self.FILES)

        assert data.resolve_class(name, "pkg.m") == expected

    def test_resolve_class_prefers_import_over_ambiguous_short_name(self, tmp_path):
        files = {
            "a.py": "class Item:\n    pass\n",
            "b.py": "class Item:\n    pass\n",
            "c.py": "from b import Item\n",
        }
        data = make_input(tmp_path, files)

        assert data.resolve_class("Item", "c") == "b.Item"
        assert data.resolve_class("Item", "elsewhere") is None  # ambiguous short name

    def test_classes_in_hint(self, tmp_path):
        data = make_input(tmp_path, self.FILES)

        found = data.classes_in_hint("dict[str, list[T]] | Local | None", "pkg.m")

        assert found == ["pkg.other.Thing", "pkg.m.Local"]


class TestEscaping:
    def test_generics(self):
        assert escape_type("list[dict]") == "list~dict~"

    def test_nested_generics(self):
        assert escape_type("dict[str, list[int]]") == "dict~str, list~int~~"

    def test_union_and_string_annotation(self):
        assert escape_type("'Foo' | None") == "Foo or None"

    def test_special_characters_become_entities(self):
        assert escape_text('a;b #c "d" <e> {f} g|h') == "a#59;b #35;c #quot;d#quot; #lt;e#gt; #123;f#125; g#124;h"

    def test_newlines_become_spaces(self):
        assert escape_text("one\ntwo\r\nthree") == "one two  three"

    def test_czech_diacritics_pass_through(self):
        assert escape_text("Příliš žluťoučký kůň") == "Příliš žluťoučký kůň"

    def test_to_id(self):
        assert to_id("app.models.Order") == "app_models_Order"


def render_class(tmp_path: Path, files: dict[str, str], annotations: dict[str, str] | None = None) -> str:
    return emit_class(build_class_diagram(make_input(tmp_path, files, annotations)))


class TestClassDiagram:
    def test_snapshot_members_and_inheritance(self, tmp_path):
        files = {
            "m.py": """
                class Base:
                    def run(self) -> int:
                        return 1


                class Child(Base):
                    limit: int = 3

                    def go(self, x: int, y=2) -> str:
                        return str(x)
            """
        }

        assert render_class(tmp_path, files) == (
            "classDiagram\n"
            '    class m_Base["Base"] {\n'
            "        +run() int\n"
            "    }\n"
            '    class m_Child["Child"] {\n'
            "        +limit: int\n"
            "        +go(x: int, y) str\n"
            "    }\n"
            "    m_Base <|-- m_Child\n"
        )

    def test_visibility_and_static_methods(self, tmp_path):
        files = {
            "m.py": """
                class C:
                    def __init__(self):
                        self._protected = 1
                        self.__private = 2

                    @staticmethod
                    def make(a, b) -> "C":
                        return C()

                    @classmethod
                    def build(cls, x: int) -> None:
                        pass

                    def _helper(self):
                        pass
            """
        }

        out = render_class(tmp_path, files)

        assert "#_protected" in out
        assert "-__private" in out
        assert "+__init__()" in out  # dunder methods are public
        assert "+make(a, b)$ C" in out  # staticmethod keeps its first argument
        assert "+build(x: int)$ None" in out  # cls is dropped
        assert "#_helper()" in out

    def test_generic_type_hints(self, tmp_path):
        files = {
            "m.py": """
                class C:
                    items: list[dict[str, int]] | None

                    def f(self, x: dict[str, int]) -> list[str]:
                        return []
            """
        }

        out = render_class(tmp_path, files)

        assert "+items: list~dict~str, int~~ or None" in out
        assert "+f(x: dict~str, int~) list~str~" in out

    def test_external_and_unresolved_bases_become_bare_nodes(self, tmp_path):
        files = {
            "m.py": """
                from abc import ABC


                class A(ABC, Exception, object, Generic[T]):
                    pass
            """
        }

        diagram = build_class_diagram(make_input(tmp_path, files))
        out = emit_class(diagram)

        external = {node.label for node in diagram.classes if node.external}
        assert external == {"ABC", "Exception", "Generic"}  # object is skipped, generics stripped
        assert 'class external_ABC["ABC"]' in out
        assert "external_ABC <|-- m_A" in out
        assert "object" not in out

    def test_inheritance_resolved_through_imports(self, tmp_path):
        files = {
            "pkg/__init__.py": "",
            "pkg/base.py": "class Base:\n    pass\n",
            "pkg/child.py": "from .base import Base as B\n\n\nclass Child(B):\n    pass\n",
        }

        out = render_class(tmp_path, files)

        assert "pkg_base_Base <|-- pkg_child_Child" in out
        assert "external_" not in out

    def test_association_from_type_hint(self, tmp_path):
        files = {
            "m.py": """
                class Repo:
                    pass


                class Service:
                    repo: Repo
                    backups: list[Repo]
                    count: int
            """
        }

        diagram = build_class_diagram(make_input(tmp_path, files))

        assert [(r.kind, r.source, r.target, r.label) for r in diagram.relations] == [
            (RelationKind.associates, "m.Service", "m.Repo", "repo, backups")
        ]
        assert "m_Service --> m_Repo : repo, backups" in emit_class(diagram)

    def test_association_from_init_parameter_type(self, tmp_path):
        files = {
            "m.py": """
                class Repo:
                    pass


                class Service:
                    def __init__(self, repo: Repo):
                        self.repo = repo
            """
        }

        out = render_class(tmp_path, files)

        assert "+repo: Repo" in out
        assert "m_Service --> m_Repo : repo" in out

    def test_composition_from_constructor_call(self, tmp_path):
        files = {
            "m.py": """
                class Engine:
                    pass


                class Car:
                    def __init__(self):
                        self.engine = Engine()
                        self.spare: Engine = None
            """
        }

        diagram = build_class_diagram(make_input(tmp_path, files))

        # the composition replaces the association to the same class
        assert [(r.kind, r.target, r.label) for r in diagram.relations] == [
            (RelationKind.composes, "m.Engine", "engine")
        ]
        assert "m_Car *-- m_Engine : engine" in emit_class(diagram)

    def test_composition_through_import_alias(self, tmp_path):
        files = {
            "pkg/__init__.py": "",
            "pkg/other.py": "class Thing:\n    pass\n",
            "pkg/m.py": "from .other import Thing as T\n\n\nclass A:\n    def __init__(self):\n        self.t = T(1)\n",
        }

        assert "pkg_m_A *-- pkg_other_Thing : t" in render_class(tmp_path, files)

    def test_no_relation_for_builtin_or_unknown_types(self, tmp_path):
        files = {"m.py": "class A:\n    x: list[int]\n    y: Unknown\n"}

        assert build_class_diagram(make_input(tmp_path, files)).relations == []

    def test_self_reference(self, tmp_path):
        files = {"m.py": "class Node:\n    parent: 'Node'\n"}

        assert "m_Node --> m_Node : parent" in render_class(tmp_path, files)

    def test_note_present_and_absent(self, tmp_path):
        files = {"m.py": "class A:\n    pass\n\n\nclass B:\n    pass\n"}

        out = render_class(tmp_path, files, annotations={"m.A": 'Třída A; dělá "věci".'})

        assert 'note for m_A "Třída A#59; dělá #quot;věci#quot;."' in out
        assert "note for m_B" not in out

    def test_no_notes_without_annotations(self, tmp_path):
        assert "note for" not in render_class(tmp_path, {"m.py": "class A:\n    pass\n"})

    def test_same_short_name_uses_qualified_label(self, tmp_path):
        files = {
            "a.py": "class Item:\n    pass\n",
            "b.py": "class Item:\n    pass\n",
            "c.py": "class Other:\n    pass\n",
        }

        out = render_class(tmp_path, files)

        assert 'class a_Item["a.Item"]' in out
        assert 'class b_Item["b.Item"]' in out
        assert 'class c_Other["Other"]' in out

    def test_empty_project(self, tmp_path):
        assert render_class(tmp_path, {"m.py": "x = 1\n"}) == "classDiagram\n"


def render_sequence(
    tmp_path: Path, files: dict[str, str], entry: str, annotations: dict[str, str] | None = None, **options
) -> str:
    data = make_input(tmp_path, files, annotations)
    return emit_sequence(build_sequence_diagram(data, entry, **options))


def body(text: str) -> list[str]:
    """Diagram lines without the header and the participant declarations."""
    return [line for line in text.splitlines()[1:] if not line.strip().startswith("participant")]


FLOW = {
    "app.py": """
        import os


        class Repo:
            def save(self, x):
                return len(x)


        class Svc(Repo):
            def __init__(self):
                self.repo = Repo()

            def run(self, items):
                self.helper()
                self.save(items)
                p = os.path.join("a", "b")
                if items:
                    self.helper()
                elif p:
                    print(1)
                else:
                    self.fail()
                for i in items:
                    self.helper()
                    if i:
                        self.fail()
                try:
                    self.helper()
                except ValueError:
                    self.fail()
                finally:
                    self.helper()
                with open("x") as f:
                    self.helper()

            def helper(self):
                pass

            def fail(self):
                pass
    """
}

FLOW_EXPECTED = """\
sequenceDiagram
    participant P0 as Svc
    participant P1 as Repo
    participant P2 as os.path
    P0->>P0: helper()
    P0->>P1: save(items)
    P0->>P2: join('a', 'b')
    alt items
        P0->>P0: helper()
    else
        P0->>P0: fail()
    end
    loop for i in items
        P0->>P0: helper()
        opt i
            P0->>P0: fail()
        end
    end
    alt try
        P0->>P0: helper()
    else except ValueError
        P0->>P0: fail()
    else finally
        P0->>P0: helper()
    end
    P0->>P0: helper()
"""


class TestSequenceDiagram:
    def test_full_snapshot(self, tmp_path):
        out = render_sequence(tmp_path, FLOW, "app.Svc.run")

        assert out == FLOW_EXPECTED

    def test_builtins_and_unresolved_hidden_by_default(self, tmp_path):
        out = render_sequence(tmp_path, FLOW, "app.Svc.run")

        assert "print" not in out
        assert "open" not in out
        assert "builtins" not in out

    def test_include_builtins(self, tmp_path):
        out = render_sequence(tmp_path, FLOW, "app.Svc.run", include_builtins=True)

        assert "participant P2 as builtins" in out
        assert "P2: print(1)" in out
        assert "P2: open('x')" in out

    def test_include_unresolved(self, tmp_path):
        files = {"m.py": "def f(x):\n    x.mystery()\n    return 1\n"}

        hidden = render_sequence(tmp_path / "hidden", files, "m.f")
        shown = render_sequence(tmp_path / "shown", files, "m.f", include_unresolved=True)

        assert "mystery" not in hidden
        assert "participant P1 as unresolved" in shown
        assert "P0->>P1: x.mystery()" in shown

    def test_elif_arm_becomes_alt_branch(self, tmp_path):
        files = {
            "m.py": """
                def a(): ...
                def b(): ...
                def c(): ...

                def f(x):
                    if x == 1:
                        a()
                    elif x == 2:
                        b()
                    else:
                        c()
            """
        }

        assert body(render_sequence(tmp_path, files, "m.f")) == [
            "    alt x == 1",
            "        P0->>P0: a()",
            "    else x == 2",
            "        P0->>P0: b()",
            "    else",
            "        P0->>P0: c()",
            "    end",
        ]

    def test_single_populated_arm_is_opt(self, tmp_path):
        files = {"m.py": "def a(): ...\n\n\ndef f(x):\n    if x:\n        a()\n"}

        assert body(render_sequence(tmp_path, files, "m.f")) == ["    opt x", "        P0->>P0: a()", "    end"]

    def test_nested_blocks(self, tmp_path):
        files = {
            "m.py": """
                def a(): ...
                def b(): ...

                def f(items):
                    for i in items:
                        if i:
                            a()
                        else:
                            b()
            """
        }

        assert body(render_sequence(tmp_path, files, "m.f")) == [
            "    loop for i in items",
            "        alt i",
            "            P0->>P0: a()",
            "        else",
            "            P0->>P0: b()",
            "        end",
            "    end",
        ]

    def test_consecutive_blocks_stay_separate(self, tmp_path):
        files = {"m.py": "def a(): ...\n\n\ndef f(x, y):\n    if x:\n        a()\n    if y:\n        a()\n"}

        out = body(render_sequence(tmp_path, files, "m.f"))

        assert out.count("    opt x") == 1
        assert out.count("    opt y") == 1

    def test_while_loop_and_with_is_inline(self, tmp_path):
        files = {
            "m.py": """
                def a(): ...

                def f(x):
                    while x:
                        a()
                    with ctx() as c:
                        a()
            """
        }

        assert body(render_sequence(tmp_path, files, "m.f")) == [
            "    loop while x",
            "        P0->>P0: a()",
            "    end",
            "    P0->>P0: a()",
        ]

    def test_depth_limits_expansion(self, tmp_path):
        files = {"m.py": "def c(): ...\n\n\ndef b():\n    c()\n\n\ndef a():\n    b()\n"}

        assert body(render_sequence(tmp_path / "d1", files, "m.a", depth=1)) == ["    P0->>P0: b()"]
        assert body(render_sequence(tmp_path / "d2", files, "m.a", depth=2)) == ["    P0->>P0: b()", "    P0->>P0: c()"]

    def test_default_depth_is_three(self, tmp_path):
        files = {"m.py": "def d(): ...\n\n\ndef c():\n    d()\n\n\ndef b():\n    c()\n\n\ndef a():\n    b()\n"}

        lines = body(render_sequence(tmp_path, files, "m.a"))

        assert [line.split(": ")[1] for line in lines] == ["b()", "c()", "d()"]

    def test_direct_recursion_is_marked(self, tmp_path):
        files = {"m.py": "def f(n):\n    if n:\n        f(n - 1)\n"}

        assert body(render_sequence(tmp_path, files, "m.f", depth=10)) == [
            "    opt n",
            "        P0->>P0: f(n - 1)",
            "        Note over P0: ...recursive",
            "    end",
        ]

    def test_mutual_recursion_is_marked(self, tmp_path):
        files = {"m.py": "def a():\n    b()\n\n\ndef b():\n    a()\n"}

        assert body(render_sequence(tmp_path, files, "m.a", depth=10)) == [
            "    P0->>P0: b()",
            "    P0->>P0: a()",
            "    Note over P0: ...recursive",
        ]

    def test_instantiation_expands_init(self, tmp_path):
        files = {
            "m.py": """
                class Engine: ...


                class Car:
                    def __init__(self):
                        self.engine = Engine()


                def build():
                    return Car()
            """
        }

        out = render_sequence(tmp_path, files, "m.build")

        assert body(out) == ["    P0->>P1: Car()", "    P1->>P2: Engine()"]
        assert "participant P1 as Car" in out

    def test_instantiation_finds_inherited_init(self, tmp_path):
        files = {
            "m.py": """
                def setup(): ...


                class Base:
                    def __init__(self):
                        setup()


                class Child(Base): ...


                def build():
                    return Child()
            """
        }

        assert body(render_sequence(tmp_path, files, "m.build")) == ["    P0->>P1: Child()", "    P2->>P0: setup()"]

    def test_participants_module_mode(self, tmp_path):
        out = render_sequence(tmp_path, FLOW, "app.Svc.run", participants="module")

        assert "participant P0 as app" in out
        assert "participant P1 as os.path" in out
        assert "Svc" not in out

    def test_same_class_name_uses_qualified_label(self, tmp_path):
        files = {
            "a.py": "class Item:\n    def go(self): ...\n",
            "b.py": "class Item:\n    def run(self):\n        self.go()\n\n    def go(self): ...\n",
        }
        data = make_input(tmp_path, files)

        out = emit_sequence(build_sequence_diagram(data, "b.Item.run"))

        assert "participant P0 as b.Item" in out

    def test_labels_are_escaped_and_shortened(self, tmp_path):
        files = {"m.py": f"def a(*args): ...\n\n\ndef f():\n    a('{'x' * 80}; {{}}')\n"}

        line = body(render_sequence(tmp_path, files, "m.f"))[0]

        assert ";" not in line.split(": ", 1)[1]
        assert "..." in line
        assert len(line) < 80

    def test_summaries_add_notes_only_when_requested(self, tmp_path):
        files = {"m.py": "def a(): ...\n\n\ndef f():\n    a()\n"}
        notes = {"m.a": "Dělá a."}

        without = render_sequence(tmp_path / "off", files, "m.f", annotations=notes)
        with_summaries = render_sequence(tmp_path / "on", files, "m.f", annotations=notes, summaries=True)

        assert "Note over" not in without
        assert body(with_summaries) == ["    P0->>P0: a()", "    Note over P0: Dělá a."]

    def test_summaries_without_annotations_are_skipped(self, tmp_path):
        files = {"m.py": "def a(): ...\n\n\ndef f():\n    a()\n"}

        assert body(render_sequence(tmp_path, files, "m.f", summaries=True)) == ["    P0->>P0: a()"]

    def test_entry_without_calls(self, tmp_path):
        out = render_sequence(tmp_path, {"m.py": "def f():\n    return 1\n"}, "m.f")

        assert out == "sequenceDiagram\n    participant P0 as m\n"

    def test_entry_suffix_is_accepted(self, tmp_path):
        assert "P0->>P0: helper()" in render_sequence(tmp_path, FLOW, "Svc.run")

    def test_unknown_entry_suggests_candidates(self, tmp_path):
        data = make_input(tmp_path, FLOW)

        with pytest.raises(UnknownEntryError, match=r"app\.Svc\.run"):
            build_sequence_diagram(data, "app.Svc.rnu")

    def test_ambiguous_entry_is_rejected(self, tmp_path):
        files = {"a.py": "def go(): ...\n", "b.py": "def go(): ...\n"}
        data = make_input(tmp_path, files)

        with pytest.raises(UnknownEntryError, match="ambiguous"):
            build_sequence_diagram(data, "go")


FLOW_PLANTUML_EXPECTED = """\
@startuml
participant "Svc" as P0
participant "Repo" as P1
participant "os.path" as P2
P0 -> P0 : helper()
P0 -> P1 : save(items)
P0 -> P2 : join('a', 'b')
alt items
    P0 -> P0 : helper()
else
    P0 -> P0 : fail()
end
loop for i in items
    P0 -> P0 : helper()
    opt i
        P0 -> P0 : fail()
    end
end
alt try
    P0 -> P0 : helper()
else except ValueError
    P0 -> P0 : fail()
else finally
    P0 -> P0 : helper()
end
P0 -> P0 : helper()
@enduml
"""


class TestPlantUmlEscaping:
    def test_plain_text_is_unchanged(self):
        assert plantuml.escape_text("join('a', 'b') a/b snake_case a-b") == "join('a', 'b') a/b snake_case a-b"

    def test_czech_diacritics_pass_through(self):
        assert plantuml.escape_text("Příliš žluťoučký kůň") == "Příliš žluťoučký kůň"

    def test_newlines_become_spaces(self):
        assert plantuml.escape_text("one\ntwo\r\nthree") == "one two  three"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("__init__", "~_~_init~_~_"),  # would be underlined
            ("**b**", "~*~*b~*~*"),  # bold
            ("//i//", "~/~/i~/~/"),  # italic
            ("a -- b", "a ~-~- b"),  # strike-through
            ("~~w~~", "~~~~w~~~~"),  # wave underline
            ('""m""', '~"~"m~"~"'),  # monospace
        ],
    )
    def test_creole_markers_are_escaped(self, text, expected):
        assert plantuml.escape_text(text) == expected

    def test_tag_like_text_is_escaped(self):
        assert plantuml.escape_text("<b>x</b> a < b") == "~<b>x~</b> a < b"

    def test_backslash_becomes_unicode_escape_after_tag_escaping(self):
        # the escape itself starts with "<" and must not be escaped again
        assert plantuml.escape_text("a\\nb") == "a<U+005C>nb"

    def test_name_has_no_double_quotes(self):
        assert plantuml.escape_name('say "hi"') == "say 'hi'"

    def test_type_drops_string_annotation_quotes_and_keeps_generics(self):
        assert plantuml.escape_type("'Foo' | list[dict[str, int]]") == "Foo | list[dict[str, int]]"


class TestPlantUmlClassDiagram:
    def render(self, tmp_path, files, annotations=None):
        return plantuml.emit_class(build_class_diagram(make_input(tmp_path, files, annotations)))

    def test_snapshot_members_and_inheritance(self, tmp_path):
        files = {
            "m.py": """
                class Base:
                    def run(self) -> int:
                        return 1


                class Child(Base):
                    limit: int = 3

                    def go(self, x: int, y=2) -> str:
                        return str(x)
            """
        }

        assert self.render(tmp_path, files) == (
            "@startuml\n"
            'class "Base" as m_Base {\n'
            "    +run() : int\n"
            "}\n"
            'class "Child" as m_Child {\n'
            "    +limit : int\n"
            "    +go(x: int, y) : str\n"
            "}\n"
            "m_Base <|-- m_Child\n"
            "@enduml\n"
        )

    def test_visibility_static_and_dunder_names(self, tmp_path):
        files = {
            "m.py": """
                class C:
                    def __init__(self):
                        self._protected = 1
                        self.__private = 2

                    @staticmethod
                    def make(a, b) -> "C":
                        return C()

                    @classmethod
                    def build(cls, x: int) -> None:
                        pass
            """
        }

        out = self.render(tmp_path, files)

        assert "#_protected" in out
        assert "-__private" in out
        assert "+__init__()" in out  # member names are not Creole-escaped, PlantUML shows them literally
        assert "{static} +make(a, b) : C" in out  # quotes of the string annotation are dropped
        assert "{static} +build(x: int) : None" in out

    def test_generic_and_union_type_hints_are_kept(self, tmp_path):
        files = {"m.py": "class C:\n    items: list[dict[str, int]] | None\n"}

        assert "+items : list[dict[str, int]] | None" in self.render(tmp_path, files)

    def test_relations(self, tmp_path):
        files = {
            "m.py": """
                class Engine:
                    pass


                class Repo:
                    pass


                class Car(Engine):
                    def __init__(self, repo: Repo):
                        self.repo = repo
                        self.engine = Engine()
            """
        }

        out = self.render(tmp_path, files)

        assert "m_Engine <|-- m_Car" in out
        assert "m_Car *-- m_Engine : engine" in out
        assert "m_Car --> m_Repo : repo" in out

    def test_external_base_becomes_bare_class(self, tmp_path):
        files = {"m.py": "from abc import ABC\n\n\nclass A(ABC):\n    pass\n"}

        out = self.render(tmp_path, files)

        assert 'class "ABC" as external_ABC\n' in out
        assert "external_ABC <|-- m_A" in out

    def test_note_present_and_absent(self, tmp_path):
        files = {"m.py": "class A:\n    pass\n\n\nclass B:\n    pass\n"}

        out = self.render(tmp_path, files, annotations={"m.A": "Třída A: dělá __věci__."})

        assert "note right of m_A : Třída A: dělá ~_~_věci~_~_." in out
        assert "note right of m_B" not in out

    def test_same_short_name_uses_qualified_label(self, tmp_path):
        files = {"a.py": "class Item:\n    pass\n", "b.py": "class Item:\n    pass\n"}

        out = self.render(tmp_path, files)

        assert 'class "a.Item" as a_Item' in out
        assert 'class "b.Item" as b_Item' in out

    def test_empty_project(self, tmp_path):
        assert self.render(tmp_path, {"m.py": "x = 1\n"}) == "@startuml\n@enduml\n"


class TestPlantUmlSequenceDiagram:
    def render(self, tmp_path, files, entry, annotations=None, **options):
        data = make_input(tmp_path, files, annotations)
        return plantuml.emit_sequence(build_sequence_diagram(data, entry, **options))

    def test_full_snapshot(self, tmp_path):
        assert self.render(tmp_path, FLOW, "app.Svc.run") == FLOW_PLANTUML_EXPECTED

    def test_nested_blocks_and_recursion_note(self, tmp_path):
        files = {
            "m.py": """
                def f(items):
                    for i in items:
                        if i:
                            f(i)
            """
        }

        assert self.render(tmp_path, files, "m.f", depth=10).splitlines() == [
            "@startuml",
            'participant "m" as P0',
            "loop for i in items",
            "    opt i",
            "        P0 -> P0 : f(i)",
            "        note over P0 : ...recursive",
            "    end",
            "end",
            "@enduml",
        ]

    def test_summaries_become_notes(self, tmp_path):
        files = {"m.py": "def a(): ...\n\n\ndef f():\n    a()\n"}

        out = self.render(tmp_path, files, "m.f", annotations={"m.a": "Dělá a."}, summaries=True)

        assert "note over P0 : Dělá a." in out

    def test_markup_in_call_labels_is_escaped(self, tmp_path):
        files = {"m.py": "def a(*args): ...\n\n\ndef f():\n    a('x\\ny', __name__, 1 - -1)\n"}

        line = self.render(tmp_path, files, "m.f").splitlines()[2]

        assert "~_~_name~_~_" in line
        assert "~-~-" not in line  # "- -" is not a doubled marker
        assert "<U+005C>n" in line
        assert "\\" not in line

    def test_entry_without_calls(self, tmp_path):
        out = self.render(tmp_path, {"m.py": "def f():\n    return 1\n"}, "m.f")

        assert out.splitlines() == ["@startuml", 'participant "m" as P0', "@enduml"]


class TestRenderCli:
    def run(self, tmp_path, *args, annotations=None):
        out = make_json(tmp_path, FLOW, annotations)
        return CliRunner().invoke(main, ["render", "--input", str(out), *args]), out

    def test_class_diagram_to_stdout(self, tmp_path):
        result, _ = self.run(tmp_path, "--diagram", "class")

        assert result.exit_code == 0
        assert result.stdout.startswith("classDiagram\n")
        assert "app_Repo <|-- app_Svc" in result.stdout

    def test_sequence_diagram_to_stdout(self, tmp_path):
        result, _ = self.run(tmp_path, "--diagram", "sequence", "--entry", "app.Svc.run")

        assert result.exit_code == 0
        assert result.stdout == FLOW_EXPECTED

    def test_sequence_options_are_passed_on(self, tmp_path):
        result, _ = self.run(
            tmp_path, "--diagram", "sequence", "--entry", "Svc.run", "--participants", "module",
            "--include-builtins", "--depth", "1",
        )

        assert "participant P0 as app" in result.stdout
        assert "builtins" in result.stdout

    def test_summaries_flag(self, tmp_path):
        result, _ = self.run(
            tmp_path, "--diagram", "sequence", "--entry", "app.Svc.run", "--summaries",
            annotations={"app.Svc.helper": "Pomocná metoda."},
        )

        assert "Note over P0: Pomocná metoda." in result.stdout

    def test_all_to_stdout_without_entry_warns(self, tmp_path):
        result, _ = self.run(tmp_path)

        assert result.exit_code == 0
        assert result.stdout.startswith("classDiagram")
        assert "sequenceDiagram" not in result.stdout
        assert "skipping the sequence diagram" in result.stderr

    def test_all_to_stdout_with_entry_prints_both(self, tmp_path):
        result, _ = self.run(tmp_path, "--entry", "app.Svc.run")

        assert "classDiagram" in result.stdout
        assert "sequenceDiagram" in result.stdout

    def test_output_file(self, tmp_path):
        target = tmp_path / "diagrams" / "classes.mmd"

        result, _ = self.run(tmp_path, "--diagram", "class", "--output", str(target))

        assert result.exit_code == 0
        assert result.stdout == ""
        assert target.read_text(encoding="utf-8").startswith("classDiagram")

    def test_all_writes_a_directory(self, tmp_path):
        target = tmp_path / "diagrams"

        result, _ = self.run(tmp_path, "--entry", "app.Svc.run", "--output", str(target))

        assert result.exit_code == 0
        assert sorted(path.name for path in target.iterdir()) == ["class.mmd", "sequence_app.Svc.run.mmd"]
        assert (target / "sequence_app.Svc.run.mmd").read_text(encoding="utf-8") == FLOW_EXPECTED

    def test_sequence_requires_entry(self, tmp_path):
        result, _ = self.run(tmp_path, "--diagram", "sequence")

        assert result.exit_code == 2
        assert "--entry is required" in result.stderr

    def test_unknown_entry_fails_with_candidates(self, tmp_path):
        result, _ = self.run(tmp_path, "--diagram", "sequence", "--entry", "app.Svc.rnu")

        assert result.exit_code != 0
        assert "app.Svc.run" in result.stderr

    def test_missing_json_files_fail(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()

        result = CliRunner().invoke(main, ["render", "--input", str(empty), "--diagram", "class"])

        assert result.exit_code != 0
        assert "structure.json not found" in result.stderr

    def test_unknown_format_is_rejected(self, tmp_path):
        result, _ = self.run(tmp_path, "--format", "graphviz")

        assert result.exit_code == 2

    def test_plantuml_class_diagram_to_stdout(self, tmp_path):
        result, _ = self.run(tmp_path, "--format", "plantuml", "--diagram", "class")

        assert result.exit_code == 0
        assert result.stdout.startswith("@startuml\n")
        assert result.stdout.endswith("@enduml\n")
        assert "app_Repo <|-- app_Svc" in result.stdout

    def test_plantuml_sequence_diagram_to_stdout(self, tmp_path):
        result, _ = self.run(
            tmp_path, "--format", "plantuml", "--diagram", "sequence", "--entry", "app.Svc.run"
        )

        assert result.exit_code == 0
        assert result.stdout == FLOW_PLANTUML_EXPECTED

    def test_plantuml_all_writes_puml_files(self, tmp_path):
        target = tmp_path / "diagrams"

        result, _ = self.run(
            tmp_path, "--format", "plantuml", "--entry", "app.Svc.run", "--output", str(target)
        )

        assert result.exit_code == 0
        assert sorted(path.name for path in target.iterdir()) == ["class.puml", "sequence_app.Svc.run.puml"]
        assert (target / "sequence_app.Svc.run.puml").read_text(encoding="utf-8") == FLOW_PLANTUML_EXPECTED

    def test_depth_must_be_positive(self, tmp_path):
        result, _ = self.run(tmp_path, "--diagram", "sequence", "--entry", "Svc.run", "--depth", "0")

        assert result.exit_code == 2

    def test_renders_after_sources_are_deleted(self, tmp_path):
        out = make_json(tmp_path, FLOW)
        shutil.rmtree(tmp_path / "src")

        result = CliRunner().invoke(main, ["render", "--input", str(out), "--entry", "app.Svc.run"])

        assert result.exit_code == 0
        assert "sequenceDiagram" in result.stdout
