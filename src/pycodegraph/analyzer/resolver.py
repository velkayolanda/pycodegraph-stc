"""Target resolution - resolve call targets to fully qualified names.

The resolver works purely on the data model (``Project``) plus the AST of the call
expression being resolved.  It never reads source files itself.

Two layers:

* :class:`ProjectIndex` - project-wide symbol tables built from ``structure.json`` data:
  import maps (with relative imports made absolute), classes, methods, MRO, attribute types.
* :class:`Resolver` - classifies one call expression in the context of a :class:`Scope`
  (the function being analyzed) and performs lightweight type inference.

Types are plain strings: a project class id (``app.models.Order``), ``builtins.<name>`` for
builtin types, or a dotted external name (``pathlib.Path``).  No ``jedi`` is used.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field

from pycodegraph.model import ClassDef, FunctionDef, GlobalVar, Module, Project, TargetCategory

BUILTIN_NAMES = frozenset(dir(builtins))
BUILTIN_TYPES = frozenset(name for name in BUILTIN_NAMES if isinstance(getattr(builtins, name), type))

# typing aliases that stand for builtin container types
_TYPING_ALIASES = {
    "typing.List": "builtins.list",
    "typing.Dict": "builtins.dict",
    "typing.Set": "builtins.set",
    "typing.FrozenSet": "builtins.frozenset",
    "typing.Tuple": "builtins.tuple",
    "typing.Type": "builtins.type",
}

_MARKER_BASES = frozenset({"typing.Generic", "typing.Protocol", "builtins.object", "abc.ABC"})

_WRAPPER_TYPES = frozenset({"Optional", "Annotated", "Final", "ClassVar", "Required", "NotRequired"})


def qualify(module: str, name: str) -> str:
    """Join a module name and a local name (the top-level ``__init__`` module has an empty name)."""
    return f"{module}.{name}" if module else name


def dotted_parts(expr: ast.expr) -> list[str] | None:
    """Return ``["a", "b", "c"]`` for the expression ``a.b.c`` or None if it is not a plain dotted name."""
    parts: list[str] = []
    node = expr
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def literal_type(expr: ast.expr) -> str | None:
    """Return the builtin type of a literal/display expression, or None."""
    if isinstance(expr, ast.Constant):
        if expr.value is None or expr.value is Ellipsis:
            return None
        return f"builtins.{type(expr.value).__name__}"
    if isinstance(expr, ast.JoinedStr):
        return "builtins.str"
    if isinstance(expr, ast.List | ast.ListComp):
        return "builtins.list"
    if isinstance(expr, ast.Dict | ast.DictComp):
        return "builtins.dict"
    if isinstance(expr, ast.Set | ast.SetComp):
        return "builtins.set"
    if isinstance(expr, ast.Tuple):
        return "builtins.tuple"
    return None


def import_binding(
    current_module: str,
    is_package: bool,
    *,
    module: str,
    name: str | None,
    alias: str | None,
    level: int,
) -> tuple[str, str] | None:
    """Compute ``(local_name, qualified_target)`` bound by one imported name.

    Relative imports are made absolute.  Returns None for star imports and for relative
    imports that climb above the top-level package.
    """
    if name is None:
        if alias:
            return alias, module
        top = module.split(".")[0]
        return top, top

    if name == "*":
        return None

    base = module
    if level > 0:
        parts = current_module.split(".") if current_module else []
        package = parts if is_package else parts[:-1]
        up = level - 1
        if up > len(package):
            return None
        package = package[: len(package) - up]
        base = ".".join([*package, module] if module else package)

    return alias or name, qualify(base, name)


@dataclass(frozen=True)
class Symbol:
    """Result of resolving a dotted name against the project."""

    kind: str
    qname: str
    rest: tuple[str, ...] = ()
    via_import: bool = False


@dataclass(frozen=True)
class FuncInfo:
    """A function or method known from structure.json."""

    definition: FunctionDef
    module: str
    class_id: str | None


@dataclass(frozen=True)
class MethodHit:
    """A method found through the MRO."""

    method_id: str
    owner: str
    external: bool = False


class ProjectIndex:
    """Project-wide symbol tables used for target resolution."""

    def __init__(self, project: Project) -> None:
        self.modules: dict[str, Module] = {m.name: m for m in project.modules if m.name}
        self._package_flags: dict[str, bool] = {m.name: _is_package(m) for m in project.modules}

        self.classes: dict[str, ClassDef] = {}
        self.class_module: dict[str, str] = {}
        self.func_info: dict[str, FuncInfo] = {}
        self.methods: dict[str, dict[str, FunctionDef]] = {}
        self.global_vars: dict[str, tuple[GlobalVar, str]] = {}

        for module in project.modules:
            for func in module.functions:
                self.func_info[func.id] = FuncInfo(func, module.name, None)
            for cls in module.classes:
                self.classes[cls.id] = cls
                self.class_module[cls.id] = module.name
                self.methods[cls.id] = {m.name: m for m in cls.methods}
                for method in cls.methods:
                    self.func_info[method.id] = FuncInfo(method, module.name, cls.id)
            for var in module.globals:
                self.global_vars[var.id] = (var, module.name)

        self.import_maps: dict[str, dict[str, str]] = {m.name: self._build_import_map(m) for m in project.modules}

        self._bases: dict[str, list[str]] = {}
        for cid, cls in self.classes.items():
            self._bases[cid] = self._resolve_bases(cls, self.class_module[cid])

        self._mro_cache: dict[str, list[str]] = {}
        self._attr_cache: dict[str, dict[str, str]] = {}
        self._global_type_cache: dict[str, str | None] = {}


    def is_package(self, module: str) -> bool:
        return self._package_flags.get(module, False)

    def _build_import_map(self, module: Module) -> dict[str, str]:
        mapping: dict[str, str] = {}
        is_pkg = self.is_package(module.name)
        for imp in module.imports:
            binding = import_binding(
                module.name,
                is_pkg,
                module=imp.module,
                name=imp.name,
                alias=imp.alias,
                level=imp.relative_level if imp.is_relative else 0,
            )
            if binding:
                mapping[binding[0]] = binding[1]
        return mapping


    def resolve_path(
        self,
        module: str,
        parts: list[str],
        extra_imports: dict[str, str] | None = None,
    ) -> Symbol | None:
        """Resolve a dotted name as seen from ``module``.

        ``extra_imports`` is an overlay of function-local imports (they win over everything).
        Returns None when the root name is not defined/imported (builtin or unknown).
        """
        root, *tail = parts
        if extra_imports and root in extra_imports:
            return self._canonicalize([*extra_imports[root].split("."), *tail], 0)

        qn = qualify(module, root)
        if qn in self.classes:
            return Symbol("class", qn, tuple(tail))
        info = self.func_info.get(qn)
        if info is not None and info.class_id is None:
            return Symbol("function", qn, tuple(tail))
        if qn in self.global_vars:
            return Symbol("global", qn, tuple(tail))

        target = self.import_maps.get(module, {}).get(root)
        if target is None:
            return None
        return self._canonicalize([*target.split("."), *tail], 0)

    def _canonicalize(self, parts: list[str], depth: int) -> Symbol:
        """Resolve an absolute dotted path, following re-exports through project ``__init__`` modules."""
        split = 0
        for i in range(len(parts), 0, -1):
            if ".".join(parts[:i]) in self.modules:
                split = i
                break
        if split == 0:
            return Symbol("external", ".".join(parts), (), True)

        module = ".".join(parts[:split])
        rest = parts[split:]
        if not rest:
            return Symbol("module", module, (), True)

        name, *tail = rest
        qn = f"{module}.{name}"
        if qn in self.classes:
            return Symbol("class", qn, tuple(tail), True)
        info = self.func_info.get(qn)
        if info is not None and info.class_id is None:
            return Symbol("function", qn, tuple(tail), True)
        if qn in self.global_vars:
            return Symbol("global", qn, tuple(tail), True)

        forwarded = self.import_maps.get(module, {}).get(name)
        if forwarded is not None and depth < 8:
            return self._canonicalize([*forwarded.split("."), *tail], depth + 1)
        return Symbol("external", ".".join(parts), (), True)


    def resolve_type_text(self, text: str, module: str) -> str | None:
        """Resolve an annotation given as source text to a type string, or None."""
        try:
            expr = ast.parse(text.strip(), mode="eval").body
        except SyntaxError:
            return None
        return self._resolve_type_expr(expr, module, 0)

    def _resolve_type_expr(self, expr: ast.expr, module: str, depth: int) -> str | None:
        if depth > 4:
            return None
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):  # forward reference
            try:
                inner = ast.parse(expr.value.strip(), mode="eval").body
            except SyntaxError:
                return None
            return self._resolve_type_expr(inner, module, depth + 1)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return self._single_member(_flatten_union(expr), module, depth)
        if isinstance(expr, ast.Subscript):
            outer = dotted_parts(expr.value)
            outer_name = outer[-1] if outer else ""
            sub = expr.slice
            if outer_name in _WRAPPER_TYPES:
                inner = sub.elts[0] if isinstance(sub, ast.Tuple) and sub.elts else sub
                return self._resolve_type_expr(inner, module, depth + 1)
            if outer_name == "Union":
                members = sub.elts if isinstance(sub, ast.Tuple) else [sub]
                return self._single_member(members, module, depth)
            return self._resolve_type_expr(expr.value, module, depth + 1)  # ``list[Foo]`` -> ``list``
        parts = dotted_parts(expr)
        if parts is None:
            return None
        return self.resolve_type_parts(module, parts)

    def _single_member(self, members: list[ast.expr], module: str, depth: int) -> str | None:
        real = [m for m in members if not (isinstance(m, ast.Constant) and m.value is None)]
        if len(real) != 1:
            return None
        return self._resolve_type_expr(real[0], module, depth + 1)

    def resolve_type_parts(self, module: str, parts: list[str]) -> str | None:
        """Resolve a dotted name used as a *type* (annotation or base class)."""
        sym = self.resolve_path(module, parts)
        if sym is None:
            if len(parts) == 1 and parts[0] in BUILTIN_TYPES:
                return f"builtins.{parts[0]}"
            return None
        if sym.rest:
            return None
        if sym.kind == "class":
            return sym.qname
        if sym.kind == "external":
            if sym.qname.startswith("typing."):
                return _TYPING_ALIASES.get(sym.qname)
            return sym.qname
        return None

    def static_value_type(self, expr: ast.expr, module: str) -> str | None:
        """Type of an expression that needs no function context (class attribute / global values)."""
        lit = literal_type(expr)
        if lit:
            return lit
        if isinstance(expr, ast.Call):
            parts = dotted_parts(expr.func)
            if parts is None:
                return None
            sym = self.resolve_path(module, parts)
            if sym is None:
                if len(parts) == 1 and parts[0] in BUILTIN_TYPES:
                    return f"builtins.{parts[0]}"
                return None
            if sym.kind == "class" and not sym.rest:
                return sym.qname
        return None

    def return_type_of(self, func_id: str) -> str | None:
        info = self.func_info.get(func_id)
        if info is None or not info.definition.return_type:
            return None
        return self.resolve_type_text(info.definition.return_type, info.module)

    def global_type(self, var_id: str) -> str | None:
        if var_id in self._global_type_cache:
            return self._global_type_cache[var_id]
        var, module = self.global_vars[var_id]
        result: str | None = None
        if var.type_hint:
            result = self.resolve_type_text(var.type_hint, module)
        if result is None and var.value:
            try:
                result = self.static_value_type(ast.parse(var.value, mode="eval").body, module)
            except SyntaxError:
                result = None
        self._global_type_cache[var_id] = result
        return result


    def _resolve_bases(self, cls: ClassDef, module: str) -> list[str]:
        resolved: list[str] = []
        for base in cls.bases:
            try:
                expr = ast.parse(base.raw, mode="eval").body
            except SyntaxError:
                continue
            if isinstance(expr, ast.Subscript):  # ``Generic[T]``, ``Base[int]``
                expr = expr.value
            parts = dotted_parts(expr)
            if parts is None:
                continue
            qname = self.resolve_type_parts(module, parts)
            if qname and qname not in _MARKER_BASES:
                resolved.append(qname)
        return resolved

    def mro(self, class_id: str) -> list[str]:
        """Linearized ancestors of a class (C3 where consistent); project classes and external names."""
        if class_id not in self._mro_cache:
            self._mro_cache[class_id] = self._linearize(class_id, ())
        return self._mro_cache[class_id]

    def _linearize(self, class_id: str, stack: tuple[str, ...]) -> list[str]:
        if class_id in stack or class_id not in self.classes:
            return [class_id]
        bases = self._bases.get(class_id, [])
        sequences = [self._linearize(b, (*stack, class_id)) for b in bases]
        sequences.append(list(bases))
        merged: list[str] = []
        while True:
            sequences = [s for s in sequences if s]
            if not sequences:
                break
            head = sequences[0][0]
            for seq in sequences:
                candidate = seq[0]
                if not any(candidate in other[1:] for other in sequences):
                    head = candidate
                    break
            merged.append(head)
            for seq in sequences:
                while head in seq:
                    seq.remove(head)
        return [class_id, *merged]

    def find_method(
        self,
        class_id: str,
        name: str,
        *,
        skip_self: bool = False,
        assume_external: bool = False,
    ) -> MethodHit | None:
        """Find ``name`` in the class or its ancestors.

        With ``assume_external`` the first external ancestor is assumed to define the method
        (used for ``super().method()``, where the method must come from somewhere).
        """
        chain = self.mro(class_id)
        if skip_self:
            chain = chain[1:]
        for owner in chain:
            if owner in self.classes:
                method = self.methods[owner].get(name)
                if method is not None:
                    return MethodHit(method.id, owner)
            elif assume_external:
                return MethodHit(f"{owner}.{name}", owner, external=True)
        return None

    def attr_type(self, class_id: str, attr: str) -> str | None:
        """Type of an instance/class attribute, looked up through the MRO."""
        for owner in self.mro(class_id):
            if owner in self.classes:
                found = self._own_attr_types(owner).get(attr)
                if found is not None:
                    return found
        return None

    def _own_attr_types(self, class_id: str) -> dict[str, str]:
        cached = self._attr_cache.get(class_id)
        if cached is not None:
            return cached

        cls = self.classes[class_id]
        module = self.class_module[class_id]
        annotated: dict[str, str] = {}
        inferred: dict[str, set[str]] = {}

        for attr in [*cls.class_attributes, *cls.instance_attributes]:
            declared = self.resolve_type_text(attr.type_hint, module) if attr.type_hint else None
            if declared:
                annotated.setdefault(attr.name, declared)
                continue
            guess = self._infer_attribute_value(cls, module, attr.value, attr.line)
            if guess:
                inferred.setdefault(attr.name, set()).add(guess)

        # An annotation wins; otherwise accept only unambiguous inferred types.
        result = {name: next(iter(types)) for name, types in inferred.items() if len(types) == 1}
        result.update(annotated)
        self._attr_cache[class_id] = result
        return result

    def _infer_attribute_value(self, cls: ClassDef, module: str, value: str | None, line: int) -> str | None:
        if not value:
            return None
        try:
            expr = ast.parse(value, mode="eval").body
        except SyntaxError:
            return None
        if isinstance(expr, ast.Name):  # ``self.repo = repo`` - use the parameter annotation
            for method in cls.methods:
                if method.line <= line <= method.end_line:
                    for arg in method.args:
                        if arg.name == expr.id and arg.type_hint:
                            return self.resolve_type_text(arg.type_hint, module)
            return None
        return self.static_value_type(expr, module)


def _is_package(module: Module) -> bool:
    return module.file.replace("\\", "/").rsplit("/", 1)[-1] == "__init__.py"


def _flatten_union(expr: ast.expr) -> list[ast.expr]:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return [*_flatten_union(expr.left), *_flatten_union(expr.right)]
    return [expr]


@dataclass(frozen=True)
class ResolvedCall:
    """Classification of one call target."""

    category: TargetCategory
    target: str | None
    result_type: str | None = None  # type of the call's value, when known


UNRESOLVED = ResolvedCall(TargetCategory.unresolved, None)


@dataclass
class Scope:
    """Everything the resolver needs to know about the function being analyzed."""

    module: str
    class_id: str | None = None
    receiver: str | None = None  # name of the ``self``/``cls`` parameter
    receiver_is_cls: bool = False
    local_names: set[str] = field(default_factory=set)  # every name bound in the function (shadows globals)
    local_types: dict[str, str | None] = field(default_factory=dict)
    nested_funcs: dict[str, str] = field(default_factory=dict)  # nested function name -> id
    local_imports: dict[str, str] = field(default_factory=dict)
    call_results: dict[int, ResolvedCall] = field(default_factory=dict)  # id(ast.Call) -> result


class Resolver:
    """Classifies call targets and infers expression types."""

    def __init__(self, index: ProjectIndex) -> None:
        self.index = index

    def resolve_call(self, scope: Scope, node: ast.Call) -> ResolvedCall:
        """Resolve a call expression.  Inner calls must have been resolved first (post-order)."""
        func = node.func
        if isinstance(func, ast.Name):
            result = self._resolve_name_call(scope, func.id)
        elif isinstance(func, ast.Attribute):
            result = self._resolve_attribute_call(scope, func)
        else:
            result = UNRESOLVED
        scope.call_results[id(node)] = result
        return result

    def type_of(self, scope: Scope, expr: ast.expr) -> str | None:
        """Best-effort type of an expression, or None."""
        idx = self.index
        if isinstance(expr, ast.Name):
            name = expr.id
            if scope.receiver and name == scope.receiver:
                return scope.class_id
            if name in scope.local_imports:
                return None
            if name in scope.local_names:
                return scope.local_types.get(name)
            sym = idx.resolve_path(scope.module, [name])
            if sym is not None and sym.kind == "global" and not sym.rest:
                return idx.global_type(sym.qname)
            return None
        if isinstance(expr, ast.Attribute):
            base = self.type_of(scope, expr.value)
            if base is not None and base in idx.classes:
                return idx.attr_type(base, expr.attr)
            parts = dotted_parts(expr)
            if parts is not None and parts[0] not in scope.local_names:
                sym = idx.resolve_path(scope.module, parts, scope.local_imports)
                if sym is not None and sym.kind == "global" and not sym.rest:
                    return idx.global_type(sym.qname)
            return None
        if isinstance(expr, ast.Call):
            result = scope.call_results.get(id(expr))
            return result.result_type if result else None
        if isinstance(expr, ast.Await):
            return self.type_of(scope, expr.value)
        return literal_type(expr)

    def _resolve_name_call(self, scope: Scope, name: str) -> ResolvedCall:
        idx = self.index
        if name in scope.nested_funcs:
            return ResolvedCall(TargetCategory.local_function, scope.nested_funcs[name])
        if scope.receiver and name == scope.receiver:
            if scope.receiver_is_cls and scope.class_id:  # ``cls(...)``
                return ResolvedCall(TargetCategory.class_instantiation, scope.class_id, scope.class_id)
            return UNRESOLVED
        if name in scope.local_names and name not in scope.local_imports:
            return UNRESOLVED  # a callable stored in a variable
        sym = idx.resolve_path(scope.module, [name], scope.local_imports)
        if sym is not None:
            return self._call_from_symbol(scope, sym)
        if name in BUILTIN_NAMES:
            result_type = f"builtins.{name}" if name in BUILTIN_TYPES else None
            return ResolvedCall(TargetCategory.builtin, f"builtins.{name}", result_type)
        return UNRESOLVED

    def _resolve_attribute_call(self, scope: Scope, func: ast.Attribute) -> ResolvedCall:
        attrs: list[str] = []
        node: ast.expr = func
        while isinstance(node, ast.Attribute):
            attrs.append(node.attr)
            node = node.value
        attrs.reverse()
        root = node

        if isinstance(root, ast.Name):
            return self._resolve_rooted_call(scope, root.id, attrs)

        if (
            isinstance(root, ast.Call)
            and isinstance(root.func, ast.Name)
            and root.func.id == "super"
            and scope.class_id
        ):
            if len(attrs) != 1:
                return UNRESOLVED
            hit = self.index.find_method(scope.class_id, attrs[0], skip_self=True, assume_external=True)
            if hit is None:
                return UNRESOLVED
            return ResolvedCall(
                TargetCategory.inherited_method, hit.method_id, self.index.return_type_of(hit.method_id)
            )

        receiver_type = self.type_of(scope, root)
        if receiver_type is None:
            return UNRESOLVED
        return self._call_on_type(receiver_type, attrs)

    def _resolve_rooted_call(self, scope: Scope, root: str, attrs: list[str]) -> ResolvedCall:
        idx = self.index
        if scope.receiver and root == scope.receiver and scope.class_id:
            if len(attrs) == 1:
                hit = idx.find_method(scope.class_id, attrs[0])
                if hit is None:
                    return UNRESOLVED
                own = hit.owner == scope.class_id
                category = TargetCategory.self_method if own else TargetCategory.inherited_method
                return ResolvedCall(category, hit.method_id, idx.return_type_of(hit.method_id))
            return self._call_on_type(scope.class_id, attrs)

        if root in scope.nested_funcs:
            return UNRESOLVED
        if root in scope.local_names and root not in scope.local_imports:
            local_type = scope.local_types.get(root)
            return self._call_on_type(local_type, attrs) if local_type else UNRESOLVED

        sym = idx.resolve_path(scope.module, [root, *attrs], scope.local_imports)
        if sym is not None:
            return self._call_from_symbol(scope, sym)
        if root in BUILTIN_TYPES and len(attrs) == 1:  # ``str.join(...)``, ``dict.fromkeys(...)``
            return ResolvedCall(TargetCategory.builtin, f"builtins.{root}.{attrs[0]}")
        return UNRESOLVED

    def _call_from_symbol(self, scope: Scope, sym: Symbol) -> ResolvedCall:
        idx = self.index
        if sym.kind == "external":
            return ResolvedCall(TargetCategory.imported_call, sym.qname)

        if sym.kind == "class":
            if not sym.rest:
                return ResolvedCall(TargetCategory.class_instantiation, sym.qname, sym.qname)
            return self._call_on_type(sym.qname, list(sym.rest))

        if sym.kind == "function":
            if sym.rest:
                return UNRESOLVED
            category = TargetCategory.imported_call if sym.via_import else TargetCategory.local_function
            return ResolvedCall(category, sym.qname, idx.return_type_of(sym.qname))

        if sym.kind == "global" and sym.rest:
            var_type = idx.global_type(sym.qname)
            return self._call_on_type(var_type, list(sym.rest)) if var_type else UNRESOLVED

        return UNRESOLVED

    def _call_on_type(self, receiver_type: str | None, attrs: list[str]) -> ResolvedCall:
        """Resolve ``<instance of receiver_type>.a.b.method()``; intermediate attrs use attribute types."""
        idx = self.index
        current = receiver_type
        for attr in attrs[:-1]:
            if current is None or current not in idx.classes:
                return UNRESOLVED
            current = idx.attr_type(current, attr)
        if current is None:
            return UNRESOLVED

        method = attrs[-1]
        if current in idx.classes:
            hit = idx.find_method(current, method)
            if hit is None:
                return UNRESOLVED
            return ResolvedCall(TargetCategory.attribute_call, hit.method_id, idx.return_type_of(hit.method_id))
        if current.startswith("builtins."):
            return ResolvedCall(TargetCategory.builtin, f"{current}.{method}")
        return ResolvedCall(TargetCategory.attribute_call, f"{current}.{method}")
