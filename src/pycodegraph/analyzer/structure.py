"""Structure extractor - generates structure.json from Python AST."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

from pycodegraph.analyzer.discovery import ModuleInfo, discover_modules
from pycodegraph.model import (
    Arg,
    Attribute,
    BaseRef,
    ClassDef,
    FunctionDef,
    GlobalVar,
    Import,
    Module,
    Project,
)

logger = logging.getLogger(__name__)


def analyze_structure(source_dir: Path | str) -> Project:
    """Analyze Python source code and extract structure.

    Parameters
    ----------
    source_dir : Path | str
        Root directory containing Python files to analyze

    Returns
    -------
    Project
        Complete project structure with all modules, classes, functions, etc.
    """
    source_root = Path(source_dir).resolve()
    modules = discover_modules(source_root)

    extracted_modules: list[Module] = []
    for module_info in modules:
        try:
            extracted_module = _extract_module(module_info, source_root)
            extracted_modules.append(extracted_module)
        except SyntaxError as e:
            logger.warning(
                f"Syntax error in {module_info.file_path}: {e}. Skipping file."
            )
        except Exception as e:
            logger.warning(
                f"Error analyzing {module_info.file_path}: {e}. Skipping file."
            )

    return Project(root=str(source_root), modules=extracted_modules)


def _extract_module(module_info: ModuleInfo, source_root: Path) -> Module:
    """Extract structure from a single Python module.

    Parameters
    ----------
    module_info : ModuleInfo
        Module discovery information
    source_root : Path
        Root directory of the project

    Returns
    -------
    Module
        Extracted module structure
    """
    source_code = module_info.file_path.read_text(encoding="utf-8")
    tree = ast.parse(source_code, filename=str(module_info.file_path))

    extractor = ModuleExtractor(module_info.module_name, module_info.relative_path)
    extractor.visit(tree)

    return Module(
        name=module_info.module_name,
        file=module_info.relative_path,
        imports=extractor.imports,
        globals=extractor.globals,
        classes=extractor.classes,
        functions=extractor.functions,
    )


class ModuleExtractor(ast.NodeVisitor):
    """AST visitor that extracts module-level entities."""

    def __init__(self, module_name: str, relative_path: str) -> None:
        """Initialize the extractor.

        Parameters
        ----------
        module_name : str
            Dotted module name (e.g., "app.models")
        relative_path : str
            Relative path to the module file
        """
        self.module_name = module_name
        self.relative_path = relative_path
        self.imports: list[Import] = []
        self.globals: list[GlobalVar] = []
        self.classes: list[ClassDef] = []
        self.functions: list[FunctionDef] = []
        self._scope_stack: list[str] = []  # Track nested scopes for qualified IDs

    def _make_id(self, name: str) -> str:
        """Create a fully qualified ID for an entity.

        Parameters
        ----------
        name : str
            Local name of the entity

        Returns
        -------
        str
            Fully qualified ID
        """
        parts = [self.module_name] + self._scope_stack + [name]
        return ".".join(p for p in parts if p)

    def visit_Import(self, node: ast.Import) -> None:
        """Extract 'import x' or 'import x as y' statements."""
        for alias in node.names:
            self.imports.append(
                Import(
                    module=alias.name,
                    name=None,
                    alias=alias.asname,
                    is_relative=False,
                    relative_level=0,
                    line=node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Extract 'from x import y' or 'from . import y' statements."""
        is_relative = node.level > 0
        module = node.module or ""

        for alias in node.names:
            self.imports.append(
                Import(
                    module=module,
                    name=alias.name,
                    alias=alias.asname,
                    is_relative=is_relative,
                    relative_level=node.level,
                    line=node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Extract annotated assignments at module level (global variables)."""
        # Only process module-level assignments (not inside classes/functions)
        if not self._scope_stack and isinstance(node.target, ast.Name):
            name = node.target.id
            type_hint = ast.unparse(node.annotation) if node.annotation else None
            value = ast.unparse(node.value) if node.value else None

            self.globals.append(
                GlobalVar(
                    name=name,
                    id=self._make_id(name),
                    type_hint=type_hint,
                    value=value,
                    line=node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Extract simple assignments at module level (global variables)."""
        # Only process module-level assignments
        if not self._scope_stack:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    name = target.id
                    # Skip private/magic variables typically
                    if not name.startswith("_"):
                        value = ast.unparse(node.value) if node.value else None
                        self.globals.append(
                            GlobalVar(
                                name=name,
                                id=self._make_id(name),
                                type_hint=None,
                                value=value,
                                line=node.lineno,
                            )
                        )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Extract class definitions."""
        # Only process top-level classes (nested classes handled separately if needed)
        if not self._scope_stack:
            class_name = node.name
            class_id = self._make_id(class_name)

            # Extract base classes
            bases: list[BaseRef] = []
            for base in node.bases:
                raw = ast.unparse(base)
                # Simple resolution: if it's just a name, we can try to resolve it
                # For now, we'll mark all as resolved=True with just the raw text
                # More sophisticated resolution would need import tracking
                bases.append(BaseRef(raw=raw, resolved_id=None, resolved=False))

            # Extract decorators
            decorators = [ast.unparse(dec) for dec in node.decorator_list]

            # Extract class-level and instance attributes
            class_attrs: list[Attribute] = []
            instance_attrs: list[Attribute] = []

            # Push class scope
            self._scope_stack.append(class_name)

            # Extract methods
            methods: list[FunctionDef] = []

            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    # Class-level annotated attribute
                    attr_name = item.target.id
                    type_hint = ast.unparse(item.annotation) if item.annotation else None
                    value = ast.unparse(item.value) if item.value else None
                    class_attrs.append(
                        Attribute(
                            name=attr_name,
                            type_hint=type_hint,
                            value=value,
                            line=item.lineno,
                        )
                    )
                elif isinstance(item, ast.Assign):
                    # Class-level simple assignment
                    for target in item.targets:
                        if isinstance(target, ast.Name):
                            attr_name = target.id
                            value = ast.unparse(item.value) if item.value else None
                            class_attrs.append(
                                Attribute(
                                    name=attr_name,
                                    type_hint=None,
                                    value=value,
                                    line=item.lineno,
                                )
                            )
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Method definition
                    method = self._extract_function(item)
                    methods.append(method)

                    # Extract instance attributes from __init__ and other methods
                    if True:  # Check all methods
                        instance_attrs.extend(self._extract_instance_attributes(item))

            # Pop class scope
            self._scope_stack.pop()

            self.classes.append(
                ClassDef(
                    name=class_name,
                    id=class_id,
                    bases=bases,
                    decorators=decorators,
                    class_attributes=class_attrs,
                    instance_attributes=instance_attrs,
                    methods=methods,
                    line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                )
            )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Extract module-level function definitions."""
        # Only process module-level functions
        if not self._scope_stack:
            func = self._extract_function(node)
            self.functions.append(func)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Extract module-level async function definitions."""
        # Only process module-level async functions
        if not self._scope_stack:
            func = self._extract_function(node)
            self.functions.append(func)

    def _extract_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> FunctionDef:
        """Extract information from a function or method definition.

        Parameters
        ----------
        node : ast.FunctionDef | ast.AsyncFunctionDef
            Function definition node

        Returns
        -------
        FunctionDef
            Extracted function information
        """
        func_name = node.name
        func_id = self._make_id(func_name)

        # Extract arguments
        args: list[Arg] = []
        for arg in node.args.args:
            arg_name = arg.arg
            type_hint = ast.unparse(arg.annotation) if arg.annotation else None
            args.append(Arg(name=arg_name, type_hint=type_hint, default=None))

        # Handle defaults (they align with the last N args)
        defaults = node.args.defaults
        if defaults:
            # Defaults are aligned with the last N arguments
            num_defaults = len(defaults)
            num_args = len(args)
            for i, default in enumerate(defaults):
                arg_index = num_args - num_defaults + i
                args[arg_index].default = ast.unparse(default)

        # Extract return type
        return_type = ast.unparse(node.returns) if node.returns else None

        # Extract decorators
        decorators = [ast.unparse(dec) for dec in node.decorator_list]

        # Check if async
        is_async = isinstance(node, ast.AsyncFunctionDef)

        return FunctionDef(
            name=func_name,
            id=func_id,
            args=args,
            return_type=return_type,
            decorators=decorators,
            is_async=is_async,
            line=node.lineno,
            end_line=node.end_lineno or node.lineno,
        )

    def _extract_instance_attributes(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> list[Attribute]:
        """Extract instance attributes from self.x = ... assignments in a method.

        Parameters
        ----------
        node : ast.FunctionDef | ast.AsyncFunctionDef
            Method definition node

        Returns
        -------
        list[Attribute]
            List of instance attributes found in the method
        """
        attributes: list[Attribute] = []
        seen_names: set[str] = set()

        for stmt in ast.walk(node):
            # Look for self.x = value assignments
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        attr_name = target.attr
                        if attr_name not in seen_names:
                            seen_names.add(attr_name)
                            value = ast.unparse(stmt.value) if stmt.value else None
                            attributes.append(
                                Attribute(
                                    name=attr_name,
                                    type_hint=None,
                                    value=value,
                                    line=stmt.lineno,
                                )
                            )
            # Look for self.x: Type = value annotated assignments
            elif isinstance(stmt, ast.AnnAssign):
                target = stmt.target
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    attr_name = target.attr
                    if attr_name not in seen_names:
                        seen_names.add(attr_name)
                        type_hint = (
                            ast.unparse(stmt.annotation) if stmt.annotation else None
                        )
                        value = ast.unparse(stmt.value) if stmt.value else None
                        attributes.append(
                            Attribute(
                                name=attr_name,
                                type_hint=type_hint,
                                value=value,
                                line=stmt.lineno,
                            )
                        )

        return attributes
