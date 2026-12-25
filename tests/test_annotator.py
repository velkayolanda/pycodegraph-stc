"""Tests for the LLM annotator (annotations.json) and the LMStudio provider."""

import json
import os
import textwrap
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from pycodegraph.analyzer.calls import analyze_calls
from pycodegraph.analyzer.structure import analyze_structure
from pycodegraph.annotator.annotate import (
    annotate_project,
    build_call_graph,
    collect_function_ids,
    topological_sort,
)
from pycodegraph.annotator.cache import AnnotationCache
from pycodegraph.annotator.context import build_signature, extract_docstring, get_entity_source
from pycodegraph.annotator.prompt import PROMPT_VERSION, build_context, get_system_prompt
from pycodegraph.annotator.providers import gemini, lmstudio
from pycodegraph.annotator.providers.base import LLMProvider
from pycodegraph.annotator.providers.gemini import GeminiProvider
from pycodegraph.annotator.providers.lmstudio import LMStudioProvider
from pycodegraph.cli import main
from pycodegraph.model import Annotations, CallsFile

SAMPLE = """
def leaf():
    return 1


def mid():
    return leaf()


def top():
    return mid()


class C:
    def method(self):
        \"\"\"Doc.\"\"\"
        return leaf()
"""

ALL_IDS = ["m.leaf", "m.mid", "m.top", "m.C.method"]


class FakeProvider(LLMProvider):
    """Records every call and returns a deterministic summary."""

    def __init__(self, model: str = "fake-model", fail_for: set[str] | None = None) -> None:
        super().__init__(model)
        self.prompts: list[str] = []
        self.contexts: list[str] = []
        self.fail_for = fail_for or set()

    @staticmethod
    def entity_of(context: str) -> str:
        return context.splitlines()[0].removeprefix("Entity ID: ")

    @property
    def called(self) -> list[str]:
        return [self.entity_of(c) for c in self.contexts]

    def generate_summary(self, prompt: str, context: str) -> str:
        self.prompts.append(prompt)
        self.contexts.append(context)
        entity = self.entity_of(context)
        if entity in self.fail_for:
            raise RuntimeError(f"boom {entity}")
        return f"summary of {entity}"


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """The cache lives in the current directory, so run every test in tmp_path."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Skip retry backoff delays."""
    monkeypatch.setattr("pycodegraph.annotator.providers.base.time.sleep", lambda _s: None)


def make_project(tmp_path: Path, with_calls: bool = True) -> Path:
    """Analyze SAMPLE and write structure.json / calls.json; return the directory holding them."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.py").write_text(textwrap.dedent(SAMPLE), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    project = analyze_structure(src)
    (out / "structure.json").write_text(project.model_dump_json(), encoding="utf-8")
    if with_calls:
        (out / "calls.json").write_text(analyze_calls(project).model_dump_json(), encoding="utf-8")
    return out


def cache_files(tmp_path: Path) -> list[Path]:
    return list((tmp_path / ".pycodegraph_cache").glob("*.json"))


class TestTopologicalSort:
    def test_callees_before_callers(self):
        graph = {"top": ["mid"], "mid": ["leaf"], "leaf": []}
        order = topological_sort(["top", "mid", "leaf"], graph)
        assert order == ["leaf", "mid", "top"]

    def test_external_callees_ignored(self):
        order = topological_sort(["a", "b"], {"a": ["os.path.join"], "b": ["a"]})
        assert order == ["a", "b"]

    def test_cycle_members_appended_at_end(self):
        graph = {"a": ["b"], "b": ["a"], "c": []}
        order = topological_sort(["a", "b", "c"], graph)
        assert order[0] == "c"
        assert sorted(order) == ["a", "b", "c"]

    def test_every_entity_returned_once(self):
        order = topological_sort(["x", "y", "z"], {})
        assert sorted(order) == ["x", "y", "z"]


class TestCallGraph:
    def test_only_resolved_targets(self, tmp_path):
        out = make_project(tmp_path)
        calls = CallsFile.model_validate_json((out / "calls.json").read_text(encoding="utf-8"))
        graph = build_call_graph(calls)
        assert graph["m.top"] == ["m.mid"]
        assert graph["m.mid"] == ["m.leaf"]
        assert graph["m.C.method"] == ["m.leaf"]

    def test_unresolved_calls_left_out(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "m.py").write_text("def f(x):\n    x.whatever()\n", encoding="utf-8")
        calls = analyze_calls(analyze_structure(src))
        assert build_call_graph(calls) == {"m.f": []}

    def test_collect_function_ids_includes_methods(self, tmp_path):
        out = make_project(tmp_path)
        from pycodegraph.model import Project

        project = Project.model_validate_json((out / "structure.json").read_text(encoding="utf-8"))
        assert sorted(collect_function_ids(project)) == sorted(ALL_IDS)


class TestContext:
    def test_get_entity_source_method(self, tmp_path):
        out = make_project(tmp_path)
        from pycodegraph.model import Project

        project = Project.model_validate_json((out / "structure.json").read_text(encoding="utf-8"))
        entity_type, signature, source = get_entity_source("m.C.method", project.modules[0], Path(project.root))
        assert entity_type == "method"
        assert signature.startswith("def method") and signature.endswith(":")
        assert "return leaf()" in source
        assert extract_docstring(source) == "Doc."

    def test_get_entity_source_unknown(self, tmp_path):
        out = make_project(tmp_path)
        from pycodegraph.model import Project

        project = Project.model_validate_json((out / "structure.json").read_text(encoding="utf-8"))
        assert get_entity_source("m.nope", project.modules[0], Path(project.root)) == ("unknown", None, None)

    def test_signature_with_types_and_async(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "m.py").write_text("async def f(a: int, b) -> str:\n    return ''\n", encoding="utf-8")
        func = analyze_structure(src).modules[0].functions[0]
        signature = build_signature(func)
        assert signature.startswith("async def f")
        assert "a: int" in signature and "-> str" in signature

    def test_extract_docstring_indented_and_async(self):
        assert extract_docstring('    def m(self):\n        """Indented."""\n        pass') == "Indented."
        assert extract_docstring('async def f():\n    """Async."""\n') == "Async."

    def test_extract_docstring_none(self):
        assert extract_docstring("def f():\n    return 1\n") is None
        assert extract_docstring("not python (") is None


class TestPrompt:
    def test_language_selects_prompt(self):
        assert "češtině" in get_system_prompt("cs")
        assert "Write in English" in get_system_prompt("en")

    def test_prompt_version_is_set(self):
        assert PROMPT_VERSION

    def test_context_includes_callee_summaries(self):
        context = build_context(
            entity_id="m.top",
            entity_type="function",
            signature="def top():",
            docstring="Top doc.",
            source_code="def top(): return mid()",
            callees=["m.mid", "m.other"],
            callee_summaries={"m.mid": "Does mid."},
        )
        assert context.splitlines()[0] == "Entity ID: m.top"
        assert "Docstring:\nTop doc." in context
        assert "  - m.mid: Does mid." in context
        assert "  - m.other" in context

    def test_context_omits_empty_sections(self):
        context = build_context("m.f", "function", None, None, None)
        assert context == "Entity ID: m.f\nType: function"


class TestCache:
    def test_roundtrip(self, tmp_path):
        cache = AnnotationCache(tmp_path / "c")
        key = cache.set("m.f", "src", "v1", "model", "Summary.", ["m.g"])
        assert cache.get("m.f", "src", "v1", "model", ["m.g"]) == ("Summary.", key)

    def test_miss_when_any_input_changes(self, tmp_path):
        cache = AnnotationCache(tmp_path / "c")
        cache.set("m.f", "src", "v1", "model", "Summary.", ["m.g"])
        assert cache.get("m.f", "src2", "v1", "model", ["m.g"]) is None
        assert cache.get("m.f", "src", "v2", "model", ["m.g"]) is None
        assert cache.get("m.f", "src", "v1", "other", ["m.g"]) is None
        assert cache.get("m.f", "src", "v1", "model", ["m.h"]) is None
        assert cache.get("m.x", "src", "v1", "model", ["m.g"]) is None

    def test_callee_order_does_not_matter(self, tmp_path):
        cache = AnnotationCache(tmp_path / "c")
        cache.set("m.f", "src", "v1", "model", "S", ["a", "b"])
        assert cache.get("m.f", "src", "v1", "model", ["b", "a"]) is not None

    def test_clear(self, tmp_path):
        cache = AnnotationCache(tmp_path / "c")
        cache.set("m.f", "src", "v1", "model", "S")
        cache.clear()
        assert cache.get("m.f", "src", "v1", "model") is None

    def test_corrupt_entry_is_a_miss(self, tmp_path):
        cache = AnnotationCache(tmp_path / "c")
        key = cache.set("m.f", "src", "v1", "model", "S")
        (tmp_path / "c" / f"{key}.json").write_text("not json", encoding="utf-8")
        assert cache.get("m.f", "src", "v1", "model") is None


class TestAnnotateProject:
    def test_annotates_all_functions_and_methods(self, tmp_path):
        out = make_project(tmp_path)
        provider = FakeProvider()
        annotations = annotate_project(out, provider)
        assert sorted(annotations.entries) == sorted(ALL_IDS)
        assert annotations.entries["m.top"].summary == "summary of m.top"
        assert annotations.model == "fake-model"
        assert annotations.prompt_version == PROMPT_VERSION
        assert annotations.lang == "cs"

    def test_callees_annotated_before_callers(self, tmp_path):
        out = make_project(tmp_path)
        provider = FakeProvider()
        annotate_project(out, provider)
        order = provider.called
        assert order.index("m.leaf") < order.index("m.mid") < order.index("m.top")
        assert order.index("m.leaf") < order.index("m.C.method")

    def test_callee_summary_passed_to_caller(self, tmp_path):
        out = make_project(tmp_path)
        provider = FakeProvider()
        annotate_project(out, provider)
        mid_context = provider.contexts[provider.called.index("m.mid")]
        assert "m.leaf: summary of m.leaf" in mid_context
        method_context = provider.contexts[provider.called.index("m.C.method")]
        assert "Docstring:\nDoc." in method_context

    def test_works_without_calls_json(self, tmp_path):
        out = make_project(tmp_path, with_calls=False)
        annotations = annotate_project(out, FakeProvider())
        assert sorted(annotations.entries) == sorted(ALL_IDS)

    def test_missing_structure_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            annotate_project(tmp_path, FakeProvider())

    def test_language_option(self, tmp_path):
        out = make_project(tmp_path)
        provider = FakeProvider()
        annotations = annotate_project(out, provider, lang="en")
        assert annotations.lang == "en"
        assert "Write in English" in provider.prompts[0]

    def test_failed_entity_is_skipped_and_retried(self, tmp_path):
        out = make_project(tmp_path)
        provider = FakeProvider(fail_for={"m.mid"})
        annotations = annotate_project(out, provider)
        assert "m.mid" not in annotations.entries
        assert provider.called.count("m.mid") == 3  # three attempts
        assert {"m.leaf", "m.top", "m.C.method"} <= set(annotations.entries)

    def test_dry_run_makes_no_calls(self, tmp_path):
        out = make_project(tmp_path)
        provider = FakeProvider()
        annotations = annotate_project(out, provider, dry_run=True)
        assert provider.contexts == []
        assert annotations.entries == {}

    def test_second_run_uses_cache(self, tmp_path):
        out = make_project(tmp_path)
        first = annotate_project(out, FakeProvider())
        provider = FakeProvider()
        second = annotate_project(out, provider)
        assert provider.contexts == []
        assert second.entries == first.entries
        assert all(entry.hash for entry in second.entries.values())

    def test_cache_miss_for_other_model(self, tmp_path):
        out = make_project(tmp_path)
        annotate_project(out, FakeProvider(model="a"))
        provider = FakeProvider(model="b")
        annotate_project(out, provider)
        assert sorted(provider.called) == sorted(ALL_IDS)

    def test_no_cache_neither_reads_nor_writes(self, tmp_path):
        out = make_project(tmp_path)
        annotations = annotate_project(out, FakeProvider(), use_cache=False)
        assert not (tmp_path / ".pycodegraph_cache").exists()
        assert all(entry.hash == "" for entry in annotations.entries.values())

        annotate_project(out, FakeProvider())  # populate
        provider = FakeProvider()
        annotate_project(out, provider, use_cache=False)
        assert sorted(provider.called) == sorted(ALL_IDS)

    def test_refresh_regenerates_and_repopulates_cache(self, tmp_path):
        out = make_project(tmp_path)
        annotate_project(out, FakeProvider())
        assert len(cache_files(tmp_path)) == len(ALL_IDS)

        provider = FakeProvider()
        annotations = annotate_project(out, provider, refresh_cache=True)
        assert sorted(provider.called) == sorted(ALL_IDS)  # nothing read from the old cache
        assert len(cache_files(tmp_path)) == len(ALL_IDS)  # written back
        assert all(entry.hash for entry in annotations.entries.values())

        after = FakeProvider()
        annotate_project(out, after)
        assert after.contexts == []  # next normal run is fully cached

    def test_refresh_drops_stale_entries(self, tmp_path):
        out = make_project(tmp_path)
        AnnotationCache().set("old.entity", "src", "v0", "old", "stale")
        annotate_project(out, FakeProvider(), refresh_cache=True)
        assert AnnotationCache().get("old.entity", "src", "v0", "old") is None


class TestAnnotateCli:
    @pytest.fixture
    def fake_lmstudio(self, monkeypatch):
        created: list[FakeProvider] = []

        def factory(model: str, base_url: str | None = None) -> FakeProvider:
            provider = FakeProvider(model=model)
            provider.base_url = base_url
            created.append(provider)
            return provider

        monkeypatch.setattr(lmstudio, "LMStudioProvider", factory)
        return created

    def test_writes_annotations_json(self, tmp_path, fake_lmstudio):
        out = make_project(tmp_path)
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--base-url", "http://h:1"])
        assert result.exit_code == 0, result.output
        data = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
        annotations = Annotations.model_validate(data)
        assert sorted(annotations.entries) == sorted(ALL_IDS)
        assert annotations.model == "local-model"
        assert fake_lmstudio[0].base_url == "http://h:1"

    def test_dry_run_writes_nothing(self, tmp_path, fake_lmstudio):
        out = make_project(tmp_path)
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--dry-run"])
        assert result.exit_code == 0, result.output
        assert not (out / "annotations.json").exists()
        assert fake_lmstudio[0].contexts == []

    def test_other_providers_require_model(self, tmp_path):
        out = make_project(tmp_path)
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--provider", "openai"])
        assert result.exit_code != 0
        assert "--model is required" in result.output

    def test_other_providers_not_implemented(self, tmp_path):
        out = make_project(tmp_path)
        result = CliRunner().invoke(
            main, ["annotate", "--input", str(out), "--provider", "openai", "--model", "gpt"]
        )
        assert result.exit_code != 0
        assert "not yet implemented" in result.output

    def test_gemini_provider_is_selected(self, tmp_path, monkeypatch):
        created: list[FakeProvider] = []

        def factory(model: str, base_url: str | None = None) -> FakeProvider:
            provider = FakeProvider(model=model)
            created.append(provider)
            return provider

        monkeypatch.setattr(gemini, "GeminiProvider", factory)
        out = make_project(tmp_path)
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--provider", "gemini"])
        assert result.exit_code == 0, result.output
        assert Annotations.model_validate_json((out / "annotations.json").read_text(encoding="utf-8")).model == (
            "gemini-2.5-flash"
        )
        assert len(created) == 1

    def test_gemini_without_api_key_fails_cleanly(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        out = make_project(tmp_path)
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--provider", "gemini"])
        assert result.exit_code != 0
        assert "GEMINI_API_KEY" in result.output

    def test_api_key_is_loaded_from_dotenv(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        seen: dict[str, str | None] = {}

        def factory(model: str, base_url: str | None = None) -> FakeProvider:
            seen["key"] = os.environ.get("GEMINI_API_KEY")
            return FakeProvider(model=model)

        monkeypatch.setattr(gemini, "GeminiProvider", factory)
        out = make_project(tmp_path)
        (tmp_path / ".env").write_text("GEMINI_API_KEY=from-dotenv\n", encoding="utf-8")
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--provider", "gemini"])
        assert result.exit_code == 0, result.output
        assert seen["key"] == "from-dotenv"

    def test_real_environment_wins_over_dotenv(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
        seen: dict[str, str | None] = {}

        def factory(model: str, base_url: str | None = None) -> FakeProvider:
            seen["key"] = os.environ.get("GEMINI_API_KEY")
            return FakeProvider(model=model)

        monkeypatch.setattr(gemini, "GeminiProvider", factory)
        out = make_project(tmp_path)
        (tmp_path / ".env").write_text("GEMINI_API_KEY=from-dotenv\n", encoding="utf-8")
        result = CliRunner().invoke(main, ["annotate", "--input", str(out), "--provider", "gemini"])
        assert result.exit_code == 0, result.output
        assert seen["key"] == "from-shell"

    def test_missing_structure_fails_cleanly(self, tmp_path, fake_lmstudio):
        empty = tmp_path / "empty"
        empty.mkdir()
        result = CliRunner().invoke(main, ["annotate", "--input", str(empty)])
        assert result.exit_code != 0
        assert "structure.json not found" in result.output


REAL_CLIENT = httpx.Client


def serve(monkeypatch, handler) -> list[httpx.Request]:
    """Route the provider's httpx.Client to `handler`; return the list of requests it receives."""
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    transport = httpx.MockTransport(wrapped)
    monkeypatch.setattr(lmstudio.httpx, "Client", lambda **kw: REAL_CLIENT(transport=transport, **kw))
    return seen


def reply(content: str = "", **message) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content, **message}}]})


class TestLMStudioProvider:
    def test_request_shape(self, monkeypatch):
        seen = serve(monkeypatch, lambda r: reply('{"summary": "Does X."}'))
        provider = LMStudioProvider(model="qwen", base_url="http://host:1234")
        assert provider.generate_summary("SYSTEM", "CONTEXT") == "Does X."

        request = seen[0]
        assert request.method == "POST"
        assert str(request.url) == "http://host:1234/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "qwen"
        assert body["messages"] == [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "CONTEXT"},
        ]
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 500
        assert "response_format" not in body

    def test_base_url_from_environment(self, monkeypatch):
        monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://env:9999")
        assert LMStudioProvider().api_url == "http://env:9999/v1/chat/completions"
        assert LMStudioProvider(base_url="http://arg:1").api_url == "http://arg:1/v1/chat/completions"

    def test_default_base_url(self, monkeypatch):
        monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)
        assert LMStudioProvider().api_url == "http://localhost:1234/v1/chat/completions"

    def test_reasoning_content_fallback(self, monkeypatch):
        serve(monkeypatch, lambda r: reply("", reasoning_content='{"summary": "From reasoning."}'))
        assert LMStudioProvider().generate_summary("p", "c") == "From reasoning."

    def test_json_embedded_in_text(self, monkeypatch):
        serve(monkeypatch, lambda r: reply('Sure! {"summary": "Embedded."} Hope it helps.'))
        assert LMStudioProvider().generate_summary("p", "c") == "Embedded."

    def test_plain_text_fallback_is_truncated(self, monkeypatch):
        serve(monkeypatch, lambda r: reply("x" * 500))
        assert LMStudioProvider().generate_summary("p", "c") == "x" * 200

    def test_json_without_summary_key_uses_raw_content(self, monkeypatch):
        serve(monkeypatch, lambda r: reply('{"other": 1}'))
        assert LMStudioProvider().generate_summary("p", "c") == '{"other": 1}'

    def test_http_error(self, monkeypatch):
        serve(monkeypatch, lambda r: httpx.Response(500, text="server down"))
        with pytest.raises(Exception, match="LMStudio API error: 500"):
            LMStudioProvider().generate_summary("p", "c")

    def test_connection_error(self, monkeypatch):
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        serve(monkeypatch, refuse)
        with pytest.raises(Exception, match="Failed to connect to LMStudio at http://localhost:1234"):
            LMStudioProvider(base_url="http://localhost:1234").generate_summary("p", "c")

    def test_retry_recovers_after_transient_failure(self, monkeypatch):
        responses = iter([httpx.Response(503), httpx.Response(503), reply('{"summary": "Finally."}')])
        seen = serve(monkeypatch, lambda r: next(responses))
        assert LMStudioProvider().generate_with_retry("p", "c") == "Finally."
        assert len(seen) == 3

    def test_retry_gives_up_after_three_attempts(self, monkeypatch):
        seen = serve(monkeypatch, lambda r: httpx.Response(503))
        with pytest.raises(Exception, match="LMStudio API error: 503"):
            LMStudioProvider().generate_with_retry("p", "c")
        assert len(seen) == 3

    def test_missing_httpx_gives_install_hint(self, monkeypatch):
        monkeypatch.setattr(lmstudio, "httpx", None)
        with pytest.raises(ImportError, match="pip install httpx"):
            LMStudioProvider()


def gemini_reply(text: str = "", **candidate) -> httpx.Response:
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}, **candidate}]})


def serve_gemini(monkeypatch, handler) -> list[httpx.Request]:
    """Like `serve`, but for the Gemini provider module."""
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    transport = httpx.MockTransport(wrapped)
    monkeypatch.setattr(gemini.httpx, "Client", lambda **kw: REAL_CLIENT(transport=transport, **kw))
    return seen


class TestGeminiProvider:
    @pytest.fixture(autouse=True)
    def api_key(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    def test_request_shape(self, monkeypatch):
        seen = serve_gemini(monkeypatch, lambda r: gemini_reply('{"summary": "Does X."}'))
        provider = GeminiProvider(model="gemini-test", base_url="http://host:1/")
        assert provider.generate_summary("SYSTEM", "CONTEXT") == "Does X."

        request = seen[0]
        assert request.method == "POST"
        assert str(request.url) == "http://host:1/v1beta/models/gemini-test:generateContent"
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "test-key" not in str(request.url)
        body = json.loads(request.content)
        assert body["systemInstruction"] == {"parts": [{"text": "SYSTEM"}]}
        assert body["contents"] == [{"role": "user", "parts": [{"text": "CONTEXT"}]}]
        assert body["generationConfig"]["temperature"] == 0.0
        assert body["generationConfig"]["responseMimeType"] == "application/json"

    def test_api_key_resolution(self, monkeypatch):
        assert GeminiProvider().api_key == "test-key"
        monkeypatch.delenv("GEMINI_API_KEY")
        monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
        assert GeminiProvider().api_key == "google-key"
        assert GeminiProvider(api_key="arg-key").api_key == "arg-key"

    def test_missing_api_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY")
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            GeminiProvider()

    def test_base_url_from_environment(self, monkeypatch):
        monkeypatch.setenv("GEMINI_BASE_URL", "http://env:9")
        assert GeminiProvider(model="m").api_url == "http://env:9/v1beta/models/m:generateContent"

    def test_thought_parts_are_skipped(self, monkeypatch):
        parts = [{"text": "thinking...", "thought": True}, {"text": '{"summary": "Answer."}'}]
        serve_gemini(monkeypatch, lambda r: httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]}))
        assert GeminiProvider().generate_summary("p", "c") == "Answer."

    def test_json_embedded_in_text(self, monkeypatch):
        serve_gemini(monkeypatch, lambda r: gemini_reply('Sure! {"summary": "Embedded."} Done.'))
        assert GeminiProvider().generate_summary("p", "c") == "Embedded."

    def test_plain_text_fallback_is_truncated(self, monkeypatch):
        serve_gemini(monkeypatch, lambda r: gemini_reply("x" * 500))
        assert GeminiProvider().generate_summary("p", "c") == "x" * 200

    def test_prompt_blocked(self, monkeypatch):
        serve_gemini(monkeypatch, lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}))
        with pytest.raises(Exception, match="no answer: SAFETY"):
            GeminiProvider().generate_summary("p", "c")

    def test_empty_answer(self, monkeypatch):
        serve_gemini(monkeypatch, lambda r: gemini_reply("", finishReason="MAX_TOKENS"))
        with pytest.raises(Exception, match="empty answer .*MAX_TOKENS"):
            GeminiProvider().generate_summary("p", "c")

    def test_http_error(self, monkeypatch):
        serve_gemini(monkeypatch, lambda r: httpx.Response(429, text="quota"))
        with pytest.raises(Exception, match="Gemini API error: 429"):
            GeminiProvider().generate_summary("p", "c")

    def test_connection_error(self, monkeypatch):
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        serve_gemini(monkeypatch, refuse)
        with pytest.raises(Exception, match="Failed to connect to Gemini"):
            GeminiProvider().generate_summary("p", "c")

    def test_retry_recovers_after_transient_failure(self, monkeypatch):
        monkeypatch.setattr("time.sleep", lambda s: None)
        responses = iter([httpx.Response(503), gemini_reply('{"summary": "Finally."}')])
        seen = serve_gemini(monkeypatch, lambda r: next(responses))
        assert GeminiProvider().generate_with_retry("p", "c") == "Finally."
        assert len(seen) == 2

    def test_missing_httpx_gives_install_hint(self, monkeypatch):
        monkeypatch.setattr(gemini, "httpx", None)
        with pytest.raises(ImportError, match="pip install httpx"):
            GeminiProvider()
