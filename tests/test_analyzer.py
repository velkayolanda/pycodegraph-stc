"""Tests for the analyzer module."""

import tempfile
from pathlib import Path

import pytest

from pycodegraph.analyzer.discovery import ModuleInfo, discover_modules
from pycodegraph.analyzer.structure import analyze_structure


class TestDiscovery:
    """Test module discovery functionality."""

    def test_discover_single_file(self, tmp_path):
        """Test discovering a single Python file."""
        # Create a simple Python file
        test_file = tmp_path / "test.py"
        test_file.write_text("# test file\n")

        modules = discover_modules(tmp_path)
        assert len(modules) == 1
        assert modules[0].module_name == "test"
        assert modules[0].file_path == test_file
        assert modules[0].relative_path == "test.py"

    def test_discover_package(self, tmp_path):
        """Test discovering a package with __init__.py."""
        # Create a package
        pkg_dir = tmp_path / "mypackage"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("# package init\n")
        (pkg_dir / "module.py").write_text("# module\n")

        modules = discover_modules(tmp_path)
        assert len(modules) == 2

        # Check that modules are sorted
        names = [m.module_name for m in modules]
        assert names == sorted(names)

        # Check __init__.py creates package module
        assert "mypackage" in names
        assert "mypackage.module" in names

    def test_discover_nested_package(self, tmp_path):
        """Test discovering nested packages."""
        # Create nested packages
        pkg1 = tmp_path / "pkg1"
        pkg1.mkdir()
        (pkg1 / "__init__.py").write_text("")

        pkg2 = pkg1 / "pkg2"
        pkg2.mkdir()
        (pkg2 / "__init__.py").write_text("")
        (pkg2 / "module.py").write_text("")

        modules = discover_modules(tmp_path)
        names = [m.module_name for m in modules]

        assert "pkg1" in names
        assert "pkg1.pkg2" in names
        assert "pkg1.pkg2.module" in names

    def test_ignore_hidden_dirs(self, tmp_path):
        """Test that hidden directories are ignored."""
        # Create hidden directory
        hidden = tmp_path / ".hidden"
        hidden.mkdir()
        (hidden / "test.py").write_text("")

        # Create normal file
        (tmp_path / "normal.py").write_text("")

        modules = discover_modules(tmp_path)
        assert len(modules) == 1
        assert modules[0].module_name == "normal"

    def test_ignore_venv(self, tmp_path):
        """Test that .venv directories are ignored."""
        # Create .venv directory
        venv = tmp_path / ".venv"
        venv.mkdir()
        (venv / "lib.py").write_text("")

        # Create normal file
        (tmp_path / "main.py").write_text("")

        modules = discover_modules(tmp_path)
        assert len(modules) == 1
        assert modules[0].module_name == "main"

    def test_ignore_pycache(self, tmp_path):
        """Test that __pycache__ directories are ignored."""
        # Create __pycache__ directory
        cache = tmp_path / "__pycache__"
        cache.mkdir()
        (cache / "test.pyc").write_text("")

        # Create normal file
        (tmp_path / "test.py").write_text("")

        modules = discover_modules(tmp_path)
        assert len(modules) == 1
        assert modules[0].module_name == "test"


class TestStructureExtractor:
    """Test structure extraction from Python code."""

    def test_extract_imports(self, tmp_path):
        """Test extraction of import statements."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
import os
import sys as system
from pathlib import Path
from typing import Optional as Opt
from . import utils
from ..parent import helper
""")

        project = analyze_structure(tmp_path)
        assert len(project.modules) == 1

        imports = project.modules[0].imports
        assert len(imports) == 6

        # Check import os
        assert any(i.module == "os" and i.name is None and i.alias is None for i in imports)

        # Check import sys as system
        assert any(i.module == "sys" and i.name is None and i.alias == "system" for i in imports)

        # Check from pathlib import Path
        assert any(i.module == "pathlib" and i.name == "Path" and i.alias is None for i in imports)

        # Check from typing import Optional as Opt
        assert any(i.module == "typing" and i.name == "Optional" and i.alias == "Opt" for i in imports)

        # Check relative imports
        assert any(i.is_relative and i.relative_level == 1 for i in imports)
        assert any(i.is_relative and i.relative_level == 2 for i in imports)

    def test_extract_globals(self, tmp_path):
        """Test extraction of global variables."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
MAX_SIZE: int = 100
VERSION = "1.0.0"
DEBUG: bool = True
""")

        project = analyze_structure(tmp_path)
        globals_list = project.modules[0].globals

        assert len(globals_list) == 3

        # Check MAX_SIZE
        max_size = next(g for g in globals_list if g.name == "MAX_SIZE")
        assert max_size.type_hint == "int"
        assert max_size.value == "100"
        assert max_size.id == "test.MAX_SIZE"

        # Check VERSION
        version = next(g for g in globals_list if g.name == "VERSION")
        assert version.type_hint is None
        assert version.value == "'1.0.0'"

    def test_extract_class(self, tmp_path):
        """Test extraction of class definitions."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
class Calculator:
    version: str = "1.0"

    def __init__(self, name: str) -> None:
        self.name = name
        self.result: float = 0.0

    def add(self, a: float, b: float) -> float:
        self.result = a + b
        return self.result
""")

        project = analyze_structure(tmp_path)
        classes = project.modules[0].classes

        assert len(classes) == 1
        calc = classes[0]

        # Check class basics
        assert calc.name == "Calculator"
        assert calc.id == "test.Calculator"

        # Check class attribute
        assert len(calc.class_attributes) == 1
        assert calc.class_attributes[0].name == "version"
        assert calc.class_attributes[0].type_hint == "str"

        # Check instance attributes
        instance_attrs = {a.name for a in calc.instance_attributes}
        assert "name" in instance_attrs
        assert "result" in instance_attrs

        # Check methods
        assert len(calc.methods) == 2
        method_names = {m.name for m in calc.methods}
        assert "__init__" in method_names
        assert "add" in method_names

        # Check __init__ signature
        init = next(m for m in calc.methods if m.name == "__init__")
        assert init.id == "test.Calculator.__init__"
        assert len(init.args) == 2  # self, name
        assert init.args[1].name == "name"
        assert init.args[1].type_hint == "str"
        assert init.return_type == "None"

        # Check add signature
        add = next(m for m in calc.methods if m.name == "add")
        assert len(add.args) == 3  # self, a, b
        assert add.return_type == "float"

    def test_extract_function(self, tmp_path):
        """Test extraction of module-level functions."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
def greet(name: str, greeting: str = "Hello") -> str:
    return f"{greeting}, {name}!"

@staticmethod
def helper(x: int) -> int:
    return x * 2
""")

        project = analyze_structure(tmp_path)
        functions = project.modules[0].functions

        assert len(functions) == 2

        # Check greet function
        greet = next(f for f in functions if f.name == "greet")
        assert greet.id == "test.greet"
        assert len(greet.args) == 2
        assert greet.args[0].name == "name"
        assert greet.args[0].type_hint == "str"
        assert greet.args[1].default == "'Hello'"
        assert greet.return_type == "str"
        assert greet.is_async is False

        # Check helper function
        helper = next(f for f in functions if f.name == "helper")
        assert "@staticmethod" in helper.decorators or "staticmethod" in helper.decorators

    def test_extract_async_function(self, tmp_path):
        """Test extraction of async functions."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
async def fetch_data(url: str) -> str:
    return "data"
""")

        project = analyze_structure(tmp_path)
        functions = project.modules[0].functions

        assert len(functions) == 1
        assert functions[0].is_async is True
        assert functions[0].name == "fetch_data"

    def test_extract_class_inheritance(self, tmp_path):
        """Test extraction of class inheritance."""
        test_file = tmp_path / "test.py"
        test_file.write_text("""
class Base:
    pass

class Derived(Base):
    pass

class Multiple(Base, dict):
    pass
""")

        project = analyze_structure(tmp_path)
        classes = project.modules[0].classes

        assert len(classes) == 3

        # Check Base class
        base = next(c for c in classes if c.name == "Base")
        assert len(base.bases) == 0

        # Check Derived class
        derived = next(c for c in classes if c.name == "Derived")
        assert len(derived.bases) == 1
        assert derived.bases[0].raw == "Base"

        # Check Multiple inheritance
        multiple = next(c for c in classes if c.name == "Multiple")
        assert len(multiple.bases) == 2
        base_names = {b.raw for b in multiple.bases}
        assert "Base" in base_names
        assert "dict" in base_names

    def test_syntax_error_handling(self, tmp_path):
        """Test that syntax errors are handled gracefully."""
        # Create a file with syntax error
        bad_file = tmp_path / "bad.py"
        bad_file.write_text("def bad syntax here")

        # Create a good file
        good_file = tmp_path / "good.py"
        good_file.write_text("def good(): pass")

        # Should skip bad file and continue
        project = analyze_structure(tmp_path)

        # Should only have the good module
        assert len(project.modules) == 1
        assert project.modules[0].name == "good"

    def test_qualified_ids(self, tmp_path):
        """Test that all entities have fully qualified IDs."""
        test_file = tmp_path / "mymodule.py"
        test_file.write_text("""
CONSTANT = 42

class MyClass:
    def method(self):
        pass

def my_function():
    pass
""")

        project = analyze_structure(tmp_path)
        module = project.modules[0]

        # Check global ID
        assert module.globals[0].id == "mymodule.CONSTANT"

        # Check class ID
        assert module.classes[0].id == "mymodule.MyClass"

        # Check method ID
        assert module.classes[0].methods[0].id == "mymodule.MyClass.method"

        # Check function ID
        assert module.functions[0].id == "mymodule.my_function"
