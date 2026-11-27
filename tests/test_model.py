"""Tests for Pydantic models and schema generation."""

import json
from pathlib import Path

import pytest

from pycodegraph.model import (
    Annotations,
    AnnotationEntry,
    Arg,
    Attribute,
    BaseRef,
    Call,
    CallSequence,
    CallsFile,
    ClassDef,
    ControlFlowBlock,
    FunctionDef,
    GlobalVar,
    Import,
    Module,
    Project,
    TargetCategory,
)


class TestStructureModels:
    """Test structure.json models."""

    def test_arg_round_trip(self):
        """Test Arg model serialization round-trip."""
        arg = Arg(name="x", type_hint="int", default="42")
        json_str = arg.model_dump_json()
        restored = Arg.model_validate_json(json_str)
        assert restored == arg

    def test_function_def_round_trip(self):
        """Test FunctionDef model serialization round-trip."""
        func = FunctionDef(
            name="test_func",
            id="module.test_func",
            args=[
                Arg(name="x", type_hint="int", default=None),
                Arg(name="y", type_hint="str", default="'hello'"),
            ],
            return_type="bool",
            decorators=["@staticmethod"],
            is_async=False,
            line=10,
            end_line=15,
        )
        json_str = func.model_dump_json()
        restored = FunctionDef.model_validate_json(json_str)
        assert restored == func
        assert len(restored.args) == 2
        assert restored.args[1].default == "'hello'"

    def test_async_function_def(self):
        """Test async function definition."""
        func = FunctionDef(
            name="fetch",
            id="module.fetch",
            args=[],
            return_type="None",
            decorators=[],
            is_async=True,
            line=1,
            end_line=5,
        )
        assert func.is_async is True

    def test_attribute_round_trip(self):
        """Test Attribute model serialization round-trip."""
        attr = Attribute(name="value", type_hint="int", value="42", line=5)
        json_str = attr.model_dump_json()
        restored = Attribute.model_validate_json(json_str)
        assert restored == attr

    def test_base_ref_resolved(self):
        """Test BaseRef with resolved base class."""
        base = BaseRef(raw="BaseClass", resolved_id="module.BaseClass", resolved=True)
        json_str = base.model_dump_json()
        restored = BaseRef.model_validate_json(json_str)
        assert restored == base
        assert restored.resolved is True

    def test_base_ref_unresolved(self):
        """Test BaseRef with unresolved base class."""
        base = BaseRef(raw="Generic[T]", resolved_id=None, resolved=False)
        json_str = base.model_dump_json()
        restored = BaseRef.model_validate_json(json_str)
        assert restored == base
        assert restored.resolved is False

    def test_class_def_round_trip(self):
        """Test ClassDef model serialization round-trip."""
        cls = ClassDef(
            name="MyClass",
            id="module.MyClass",
            bases=[BaseRef(raw="object", resolved_id=None, resolved=False)],
            decorators=[],
            class_attributes=[Attribute(name="version", type_hint="str", value="'1.0'", line=2)],
            instance_attributes=[Attribute(name="value", type_hint="int", value="0", line=5)],
            methods=[
                FunctionDef(
                    name="__init__",
                    id="module.MyClass.__init__",
                    args=[Arg(name="self", type_hint=None, default=None)],
                    return_type="None",
                    decorators=[],
                    is_async=False,
                    line=4,
                    end_line=6,
                )
            ],
            line=1,
            end_line=10,
        )
        json_str = cls.model_dump_json()
        restored = ClassDef.model_validate_json(json_str)
        assert restored == cls
        assert len(restored.methods) == 1
        assert restored.methods[0].name == "__init__"

    def test_import_simple(self):
        """Test simple import statement."""
        imp = Import(module="os", name=None, alias=None, is_relative=False, relative_level=0, line=1)
        json_str = imp.model_dump_json()
        restored = Import.model_validate_json(json_str)
        assert restored == imp

    def test_import_from_with_alias(self):
        """Test from import with alias."""
        imp = Import(module="pathlib", name="Path", alias="P", is_relative=False, relative_level=0, line=2)
        json_str = imp.model_dump_json()
        restored = Import.model_validate_json(json_str)
        assert restored == imp
        assert restored.alias == "P"

    def test_import_relative(self):
        """Test relative import."""
        imp = Import(module="utils", name="helper", alias=None, is_relative=True, relative_level=2, line=3)
        json_str = imp.model_dump_json()
        restored = Import.model_validate_json(json_str)
        assert restored == imp
        assert restored.is_relative is True
        assert restored.relative_level == 2

    def test_global_var_round_trip(self):
        """Test GlobalVar model serialization round-trip."""
        var = GlobalVar(name="MAX_SIZE", id="module.MAX_SIZE", type_hint="int", value="100", line=1)
        json_str = var.model_dump_json()
        restored = GlobalVar.model_validate_json(json_str)
        assert restored == var

    def test_module_round_trip(self):
        """Test Module model serialization round-trip."""
        module = Module(
            name="test.module",
            file="test/module.py",
            imports=[Import(module="os", name=None, alias=None, is_relative=False, relative_level=0, line=1)],
            globals=[GlobalVar(name="X", id="test.module.X", type_hint="int", value="1", line=3)],
            classes=[],
            functions=[],
        )
        json_str = module.model_dump_json()
        restored = Module.model_validate_json(json_str)
        assert restored == module
        assert len(restored.imports) == 1

    def test_project_round_trip(self):
        """Test Project model serialization round-trip."""
        project = Project(
            root="/path/to/project",
            modules=[
                Module(
                    name="main",
                    file="main.py",
                    imports=[],
                    globals=[],
                    classes=[],
                    functions=[],
                )
            ],
        )
        json_str = project.model_dump_json()
        restored = Project.model_validate_json(json_str)
        assert restored == project
        assert len(restored.modules) == 1


class TestCallModels:
    """Test calls.json models."""

    def test_target_category_enum(self):
        """Test TargetCategory enum values."""
        assert TargetCategory.local_function == "local_function"
        assert TargetCategory.self_method == "self_method"
        assert TargetCategory.inherited_method == "inherited_method"
        assert TargetCategory.class_instantiation == "class_instantiation"
        assert TargetCategory.imported_call == "imported_call"
        assert TargetCategory.builtin == "builtin"
        assert TargetCategory.attribute_call == "attribute_call"
        assert TargetCategory.unresolved == "unresolved"

    def test_control_flow_block_round_trip(self):
        """Test ControlFlowBlock model serialization round-trip."""
        block = ControlFlowBlock(type="if", block_id="block_1", branch="if", condition="x > 0")
        json_str = block.model_dump_json()
        restored = ControlFlowBlock.model_validate_json(json_str)
        assert restored == block

    def test_call_round_trip(self):
        """Test Call model serialization round-trip."""
        call = Call(
            step=1,
            caller_id="module.func",
            target="helper()",
            resolved_target="module.helper",
            category=TargetCategory.local_function,
            line=10,
            control_flow=[
                ControlFlowBlock(type="if", block_id="block_1", branch="if", condition="x > 0")
            ],
            args_text="()",
        )
        json_str = call.model_dump_json()
        restored = Call.model_validate_json(json_str)
        assert restored == call
        assert restored.category == TargetCategory.local_function
        assert len(restored.control_flow) == 1

    def test_call_sequence_round_trip(self):
        """Test CallSequence model serialization round-trip."""
        seq = CallSequence(
            function_id="module.main",
            calls=[
                Call(
                    step=1,
                    caller_id="module.main",
                    target="print()",
                    resolved_target=None,
                    category=TargetCategory.builtin,
                    line=5,
                    control_flow=[],
                    args_text="('hello')",
                )
            ],
        )
        json_str = seq.model_dump_json()
        restored = CallSequence.model_validate_json(json_str)
        assert restored == seq
        assert len(restored.calls) == 1

    def test_calls_file_round_trip(self):
        """Test CallsFile model serialization round-trip."""
        calls_file = CallsFile(
            root=[
                CallSequence(
                    function_id="module.main",
                    calls=[],
                )
            ]
        )
        json_str = calls_file.model_dump_json()
        restored = CallsFile.model_validate_json(json_str)
        assert restored == calls_file
        assert len(restored.root) == 1


class TestAnnotationModels:
    """Test annotations.json models."""

    def test_annotation_entry_round_trip(self):
        """Test AnnotationEntry model serialization round-trip."""
        entry = AnnotationEntry(
            summary="A helper function that processes data.",
            hash="abc123def456",
        )
        json_str = entry.model_dump_json()
        restored = AnnotationEntry.model_validate_json(json_str)
        assert restored == entry

    def test_annotations_round_trip(self):
        """Test Annotations model serialization round-trip."""
        annotations = Annotations(
            model="claude-3-5-sonnet-20241022",
            prompt_version="v1",
            lang="cs",
            entries={
                "module.func": AnnotationEntry(
                    summary="Funkce pro zpracování dat.",
                    hash="hash123",
                )
            },
        )
        json_str = annotations.model_dump_json()
        restored = Annotations.model_validate_json(json_str)
        assert restored == annotations
        assert restored.lang == "cs"
        assert "module.func" in restored.entries


class TestSchemaExport:
    """Test JSON schema export."""

    def test_structure_schema_exists(self):
        """Test that structure.schema.json exists and is valid."""
        schema_file = Path("schema/structure.schema.json")
        assert schema_file.exists(), "structure.schema.json should exist"

        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        assert "$defs" in schema or "definitions" in schema or "properties" in schema
        assert schema.get("title") == "Project"

    def test_calls_schema_exists(self):
        """Test that calls.schema.json exists and is valid."""
        schema_file = Path("schema/calls.schema.json")
        assert schema_file.exists(), "calls.schema.json should exist"

        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        assert "$defs" in schema or "definitions" in schema or "properties" in schema

    def test_annotations_schema_exists(self):
        """Test that annotations.schema.json exists and is valid."""
        schema_file = Path("schema/annotations.schema.json")
        assert schema_file.exists(), "annotations.schema.json should exist"

        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        assert "$defs" in schema or "definitions" in schema or "properties" in schema
        assert schema.get("title") == "Annotations"

    def test_schema_matches_model(self):
        """Test that exported schema matches the model definition."""
        # Generate schema from model
        project_schema = Project.model_json_schema()

        # Load exported schema
        schema_file = Path("schema/structure.schema.json")
        exported_schema = json.loads(schema_file.read_text(encoding="utf-8"))

        # Compare key fields
        assert project_schema["title"] == exported_schema["title"]
        assert project_schema["type"] == exported_schema["type"]
