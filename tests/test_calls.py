"""Tests for call extraction (calls.json)."""

import json
import textwrap
from pathlib import Path

from click.testing import CliRunner

from pycodegraph.analyzer.calls import analyze_calls
from pycodegraph.analyzer.structure import analyze_structure
from pycodegraph.cli import main
from pycodegraph.model import Call, CallsFile, TargetCategory


def run(tmp_path: Path, files: dict[str, str]) -> dict[str, list[Call]]:
    """Write files under tmp_path, analyze them and return function id -> calls."""
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    calls = analyze_calls(analyze_structure(tmp_path))
    return {seq.function_id: seq.calls for seq in calls.root}


def targets(calls: list[Call]) -> list[str]:
    return [c.target for c in calls]


def flow(call: Call) -> list[tuple[str, str]]:
    return [(b.type, b.branch) for b in call.control_flow]


class TestEvaluationOrder:
    def test_nested_calls_inner_first(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def f(x): return x
            def g(x): return x
            def main():
                f(g(1))
        """})
        calls = seqs["m.main"]
        assert targets(calls) == ["g", "f"]
        assert [c.step for c in calls] == [1, 2]
        assert calls[0].resolved_target == "m.g"
        assert calls[0].category == TargetCategory.local_function

    def test_chained_calls_left_to_right(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def main(s):
                s.strip().lower().split()
        """})
        assert [t.split(".")[-1] for t in targets(seqs["m.main"])] == ["strip", "lower", "split"]

    def test_assignment_rhs_and_arguments(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def b(x, y=None): ...
            def c(): ...
            def main():
                v = b(a(), y=c())
        """})
        assert targets(seqs["m.main"]) == ["a", "c", "b"]

    def test_lines_recorded(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def main():
                a()

                a()
        """})
        assert [c.line for c in seqs["m.main"]] == [4, 6]


class TestControlFlow:
    def test_if_elif_else_share_block_id(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def b(): ...
            def c(): ...
            def main(x):
                if x == 1:
                    a()
                elif x == 2:
                    b()
                else:
                    c()
        """})
        calls = seqs["m.main"]
        assert [flow(c) for c in calls] == [[("if", "if")], [("elif", "elif")], [("else", "else")]]
        assert len({c.control_flow[0].block_id for c in calls}) == 1

    def test_nested_if_in_else_is_not_elif(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def main(x, y):
                if x:
                    pass
                else:
                    if y:
                        a()
        """})
        (call,) = seqs["m.main"]
        assert flow(call) == [("else", "else"), ("if", "if")]

    def test_loops(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def b(): ...
            def main(items):
                for i in items:
                    a()
                while True:
                    b()
        """})
        a, b = seqs["m.main"]
        assert a.control_flow[0].type == "for"
        assert b.control_flow[0].type == "while"
        assert a.control_flow[0].block_id != b.control_flow[0].block_id

    def test_for_condition_and_nesting(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def main(items):
                for i in items:
                    if i:
                        a()
        """})
        (call,) = seqs["m.main"]
        assert [b.type for b in call.control_flow] == ["for", "if"]
        assert call.control_flow[0].condition

    def test_try_except_finally(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def b(): ...
            def c(): ...
            def main():
                try:
                    a()
                except ValueError:
                    b()
                finally:
                    c()
        """})
        calls = seqs["m.main"]
        assert [c.control_flow[0].type for c in calls] == ["try", "except", "finally"]
        assert calls[1].control_flow[0].branch == "except ValueError"
        assert len({c.control_flow[0].block_id for c in calls}) == 1

    def test_with_block(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def main():
                with open("f") as fh:
                    a()
        """})
        open_call, a_call = seqs["m.main"]
        assert open_call.category == TargetCategory.builtin
        assert a_call.control_flow[0].type == "with"
        assert open_call.control_flow == []

    def test_calls_outside_blocks_have_empty_flow(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def main():
                a()
        """})
        assert seqs["m.main"][0].control_flow == []


class TestSpecialConstructs:
    def test_comprehension_is_flattened(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(x): ...
            def main(items):
                return [a(i) for i in items]
        """})
        (call,) = seqs["m.main"]
        assert call.control_flow[0].type == "for"
        assert call.control_flow[0].branch == "comprehension"

    def test_lambda_is_flattened(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def main():
                f = lambda: a()
        """})
        assert targets(seqs["m.main"]) == ["a"]

    def test_ternary_becomes_if_else(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def b(): ...
            def main(x):
                return a() if x else b()
        """})
        a, b = seqs["m.main"]
        assert flow(a) == [("if", "if")]
        assert flow(b) == [("else", "else")]

    def test_nested_function_has_own_sequence(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            def a(): ...
            def b(): ...
            def outer():
                def inner():
                    b()
                a()
                inner()
        """})
        assert targets(seqs["m.outer"]) == ["a", "inner"]
        assert seqs["m.outer"][1].resolved_target == "m.outer.inner"
        assert targets(seqs["m.outer.inner"]) == ["b"]

    def test_async_await_is_transparent(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            async def a(): ...
            async def main():
                await a()
        """})
        (call,) = seqs["m.main"]
        assert call.resolved_target == "m.a"

    def test_function_without_calls_has_empty_sequence(self, tmp_path):
        seqs = run(tmp_path, {"m.py": "def main():\n    pass\n"})
        assert seqs["m.main"] == []


class TestResolution:
    def test_builtin(self, tmp_path):
        seqs = run(tmp_path, {"m.py": "def main(x):\n    return len(x)\n"})
        (call,) = seqs["m.main"]
        assert call.category == TargetCategory.builtin
        assert call.resolved_target == "builtins.len"

    def test_self_method_and_instantiation(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            class A:
                def helper(self): ...
                def run(self):
                    self.helper()
                    A()
        """})
        helper, inst = seqs["m.A.run"]
        assert helper.category == TargetCategory.self_method
        assert helper.resolved_target == "m.A.helper"
        assert inst.category == TargetCategory.class_instantiation
        assert inst.resolved_target == "m.A"

    def test_inherited_method_and_super(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            class Base:
                def ping(self): ...
                def go(self): ...
            class Child(Base):
                def go(self):
                    super().go()
                    self.ping()
        """})
        sup, ping = seqs["m.Child.go"]
        assert sup.category == TargetCategory.inherited_method
        assert sup.resolved_target == "m.Base.go"
        assert ping.category == TargetCategory.inherited_method
        assert ping.resolved_target == "m.Base.ping"

    def test_imports_alias_and_relative(self, tmp_path):
        seqs = run(tmp_path, {
            "pkg/__init__.py": "",
            "pkg/util.py": "def helper(): ...\n",
            "pkg/main.py": """
                import os.path as osp
                from . import util
                from .util import helper as h

                def main():
                    osp.join("a")
                    util.helper()
                    h()
            """,
        })
        join, via_module, via_alias = seqs["pkg.main.main"]
        assert join.category == TargetCategory.imported_call
        assert join.resolved_target == "os.path.join"
        assert via_module.resolved_target == "pkg.util.helper"
        assert via_alias.resolved_target == "pkg.util.helper"

    def test_attribute_type_inference(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            class Repo:
                def save(self): ...
            class Service:
                def __init__(self, repo: Repo):
                    self.repo = repo
                    self.other = Repo()
                def run(self):
                    self.repo.save()
                    self.other.save()
        """})
        first, second = seqs["m.Service.run"]
        for call in (first, second):
            assert call.category == TargetCategory.attribute_call
            assert call.resolved_target == "m.Repo.save"

    def test_local_variable_type(self, tmp_path):
        seqs = run(tmp_path, {"m.py": """
            class Repo:
                def save(self): ...
            def main():
                r = Repo()
                r.save()
        """})
        _, save = seqs["m.main"]
        assert save.resolved_target == "m.Repo.save"

    def test_unresolved_has_null_target(self, tmp_path):
        seqs = run(tmp_path, {"m.py": "def main(x):\n    x.whatever()\n"})
        (call,) = seqs["m.main"]
        assert call.category == TargetCategory.unresolved
        assert call.resolved_target is None


class TestRobustness:
    def test_syntax_error_module_is_skipped(self, tmp_path):
        (tmp_path / "ok.py").write_text("def f():\n    print(1)\n", encoding="utf-8")
        project = analyze_structure(tmp_path)
        (tmp_path / "ok.py").write_text("def f(:\n", encoding="utf-8")
        calls = analyze_calls(project)
        assert calls.root == []

    def test_cli_writes_valid_calls_json(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "m.py").write_text("def a(): ...\ndef main():\n    a()\n", encoding="utf-8")
        out = tmp_path / "out"
        result = CliRunner().invoke(main, ["analyze", "--src", str(src), "--out", str(out)])
        assert result.exit_code == 0, result.output
        data = json.loads((out / "calls.json").read_text(encoding="utf-8"))
        parsed = CallsFile.model_validate(data)
        by_id = {s.function_id: s for s in parsed.root}
        assert by_id["m.main"].calls[0].resolved_target == "m.a"
