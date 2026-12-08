"""Call sequence extractor - generates calls.json from Python AST.

For every function/method listed in ``structure.json`` (and every function nested inside one)
the extractor produces a :class:`~pycodegraph.model.CallSequence`: all call sites in
**evaluation order**, each with the stack of enclosing control-flow blocks.

Design decisions
----------------
* Order is evaluation order, not source order: calls are emitted *after* their callee
  expression and arguments (``f(g(x))`` -> ``g`` then ``f``; ``a.b().c()`` -> ``b`` then ``c``).
  ``x = f()`` evaluates the right-hand side first.
* One block id per control-flow *statement*; all arms of that statement (``if``/``elif``/``else``,
  ``try``/``except``/``else``/``finally``, ``match`` cases, loop ``else``) share it and are told
  apart by ``type``/``branch``.  ``block_id`` values are ``<kind><n>``, unique within a function.
* Header expressions run outside the block they open (``if f():`` -> ``f`` is *not* inside the
  ``if``), except where they really run inside: an ``elif`` test (only reached after the previous
  tests failed) and a ``while`` test (evaluated on every iteration).
* ``match`` cases are modelled as an ``if``/``elif``/``else`` chain (wildcard case -> ``else``).
* Comprehensions and generator expressions are **flattened** into the enclosing function as a
  ``for`` block (branch ``comprehension``); their ``if`` filters are not modelled as nested blocks.
* Lambdas are **flattened** too: calls in a lambda body appear at the lambda's position.  This
  is an approximation - the body usually runs later, when the lambda is called.
* Conditional ternaries (``a if c else b``) become an ``if``/``else`` block pair.
  Short-circuit operators (``and``/``or``) are *not* modelled; their calls are unconditional.
* Nested functions get their own sequence with id ``<outer id>.<name>`` (they are not in
  ``structure.json``).  Calling a nested function is a ``local_function`` call to that id.
  Decorators and default values of a nested ``def`` are evaluated in the enclosing function.
* Module-level code and class bodies are not analyzed (no function id to attach them to);
  nested classes are skipped entirely, consistent with ``structure.json``.
* ``super()`` itself is transparent (not emitted); ``super().m()`` is resolved through the MRO.
* ``await`` is transparent: the awaited call is recorded like any other call.
* If a function id occurs more than once (redefinition, ``@property`` + setter), the last
  definition wins, as in Python's name binding.
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from pycodegraph.analyzer.resolver import ProjectIndex, Resolver, Scope, import_binding, qualify
from pycodegraph.model import Call, CallSequence, CallsFile, ControlFlowBlock, Module, Project

logger = logging.getLogger(__name__)

type FuncNode = ast.FunctionDef | ast.AsyncFunctionDef

_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_NEW_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, *_COMPREHENSIONS)
_IMPLICIT_CLASSMETHODS = frozenset({"__new__", "__init_subclass__", "__class_getitem__"})


def analyze_calls(project: Project) -> CallsFile:
    """Extract call sequences for every function and method of ``project``.

    Parameters
    ----------
    project : Project
        Result of :func:`pycodegraph.analyzer.structure.analyze_structure`.  Source files are
        re-read from ``project.root``.

    Returns
    -------
    CallsFile
        One ``CallSequence`` per function/method (including nested functions), in source order.
    """
    resolver = Resolver(ProjectIndex(project))
    root = Path(project.root)

    sequences: list[CallSequence] = []
    for module in project.modules:
        try:
            sequences.extend(_analyze_module(module, root, resolver))
        except (OSError, SyntaxError, UnicodeDecodeError) as e:
            logger.warning(f"Could not analyze calls in {module.file}: {e}. Skipping file.")
    return CallsFile(root=sequences)


def _analyze_module(module: Module, root: Path, resolver: Resolver) -> list[CallSequence]:
    path = root / module.file
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    sequences: dict[str, CallSequence] = {}
    for node in _find_defs(tree):
        if isinstance(node, ast.ClassDef):
            class_id = qualify(module.name, node.name)
            for item in node.body:
                if isinstance(item, _FUNC_TYPES):
                    _analyze_function(item, f"{class_id}.{item.name}", module.name, class_id, None, resolver, sequences)
        else:
            _analyze_function(node, qualify(module.name, node.name), module.name, None, None, resolver, sequences)
    return list(sequences.values())


def _find_defs(node: ast.AST) -> Iterator[FuncNode | ast.ClassDef]:
    """Yield module-level functions and classes (also inside ``if``/``try`` blocks), mirroring structure.json."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (*_FUNC_TYPES, ast.ClassDef)):
            yield child
        else:
            yield from _find_defs(child)


def _analyze_function(
    node: FuncNode,
    function_id: str,
    module: str,
    class_id: str | None,
    outer: Scope | None,
    resolver: Resolver,
    sequences: dict[str, CallSequence],
) -> None:
    scope = _build_scope(node, function_id, module, class_id, outer, resolver.index)
    extractor = CallExtractor(resolver, scope, function_id)
    extractor.run(node)
    sequences[function_id] = CallSequence(function_id=function_id, calls=extractor.calls)

    for nested in extractor.nested:
        _analyze_function(nested, f"{function_id}.{nested.name}", module, scope.class_id, scope, resolver, sequences)



def _walk_scope(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Yield nodes of one function scope; nested scopes are yielded but not entered."""
    for node in nodes:
        yield node
        if not isinstance(node, _NEW_SCOPES):
            yield from _walk_scope(ast.iter_child_nodes(node))


def _all_params(args: ast.arguments) -> list[ast.arg]:
    params = [*args.posonlyargs, *args.args]
    if args.vararg:
        params.append(args.vararg)
    params.extend(args.kwonlyargs)
    if args.kwarg:
        params.append(args.kwarg)
    return params


def _build_scope(
    node: FuncNode,
    function_id: str,
    module: str,
    class_id: str | None,
    outer: Scope | None,
    index: ProjectIndex,
) -> Scope:
    is_package = index.is_package(module)
    bound: set[str] = set()
    nested: dict[str, str] = {}
    imports: dict[str, str] = {}
    declared_outer: set[str] = set()

    for n in _walk_scope(node.body):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store | ast.Del):
            bound.add(n.id)
        elif isinstance(n, _FUNC_TYPES):
            bound.add(n.name)
            nested[n.name] = f"{function_id}.{n.name}"
        elif isinstance(n, ast.ClassDef):
            bound.add(n.name)
        elif isinstance(n, ast.Import):
            for alias in n.names:
                bound.add(alias.asname or alias.name.split(".")[0])
                binding = import_binding(module, is_package, module=alias.name, name=None, alias=alias.asname, level=0)
                if binding:
                    imports[binding[0]] = binding[1]
        elif isinstance(n, ast.ImportFrom):
            for alias in n.names:
                if alias.name == "*":
                    continue
                bound.add(alias.asname or alias.name)
                binding = import_binding(
                    module,
                    is_package,
                    module=n.module or "",
                    name=alias.name,
                    alias=alias.asname,
                    level=n.level,
                )
                if binding:
                    imports[binding[0]] = binding[1]
        elif isinstance(n, ast.ExceptHandler) and n.name or isinstance(n, ast.MatchAs | ast.MatchStar) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            bound.add(n.rest)
        elif isinstance(n, ast.Global | ast.Nonlocal):
            declared_outer.update(n.names)

    params = _all_params(node.args)
    param_names = {p.arg for p in params}
    own_names = (bound | param_names) - declared_outer

    # receiver (self / cls)
    receiver: str | None = None
    receiver_is_cls = False
    scope_class = class_id
    if outer is None:
        decorators = {ast.unparse(d) for d in node.decorator_list}
        positional = [*node.args.posonlyargs, *node.args.args]
        if class_id and positional and "staticmethod" not in decorators:
            receiver = positional[0].arg
            receiver_is_cls = "classmethod" in decorators or node.name in _IMPLICIT_CLASSMETHODS
    else:
        scope_class = outer.class_id
        if outer.receiver and outer.receiver not in param_names:  # closures keep seeing ``self``
            receiver = outer.receiver
            receiver_is_cls = outer.receiver_is_cls

    # local variable types: closure types first, then own annotated parameters
    local_types: dict[str, str | None] = {}
    if outer is not None:
        local_types.update({n: t for n, t in outer.local_types.items() if n not in own_names})
    for param in params:
        if param.arg == receiver:
            continue
        is_variadic = param in (node.args.vararg, node.args.kwarg)
        hint = None if is_variadic or param.annotation is None else ast.unparse(param.annotation)
        local_types[param.arg] = index.resolve_type_text(hint, module) if hint else None

    inherited_names = (outer.local_names - declared_outer) if outer else set()

    return Scope(
        module=module,
        class_id=scope_class,
        receiver=receiver,
        receiver_is_cls=receiver_is_cls,
        local_names=own_names | inherited_names,
        local_types=local_types,
        nested_funcs={**(outer.nested_funcs if outer else {}), **nested},
        local_imports={**(outer.local_imports if outer else {}), **imports},
    )


class CallExtractor(ast.NodeVisitor):
    """Collects the calls of one function body in evaluation order."""

    def __init__(self, resolver: Resolver, scope: Scope, function_id: str) -> None:
        self.resolver = resolver
        self.scope = scope
        self.function_id = function_id
        self.calls: list[Call] = []
        self.nested: list[FuncNode] = []
        self._flow: list[ControlFlowBlock] = []
        self._step = 0
        self._block_counter = 0
        self._ambiguous: set[str] = set()  # variables assigned different types in different branches

    def run(self, node: FuncNode) -> None:
        self._visit_all(node.body)


    def _visit_all(self, nodes: Iterable[ast.AST]) -> None:
        for node in nodes:
            self.visit(node)

    def _new_block(self, kind: str) -> str:
        self._block_counter += 1
        return f"{kind}{self._block_counter}"

    @contextmanager
    def _arm(self, block: ControlFlowBlock) -> Iterator[None]:
        self._flow.append(block)
        try:
            yield
        finally:
            self._flow.pop()

    @contextmanager
    def _shadow(self, names: set[str]) -> Iterator[None]:
        """Temporarily treat ``names`` as local, untyped variables (lambda parameters, comprehension targets)."""
        scope = self.scope
        added = names - scope.local_names
        saved = {n: scope.local_types[n] for n in names if n in scope.local_types}
        scope.local_names.update(names)
        for n in names:
            scope.local_types[n] = None
        try:
            yield
        finally:
            scope.local_names.difference_update(added)
            for n in names:
                if n in saved:
                    scope.local_types[n] = saved[n]
                else:
                    scope.local_types.pop(n, None)


    def _bind(self, name: str, type_: str | None) -> None:
        types = self.scope.local_types
        if not self._flow:  # unconditional assignment overrides whatever was known
            types[name] = type_
            self._ambiguous.discard(name)
            return
        if type_ is None or name in self._ambiguous:
            return
        previous = types.get(name)
        if previous is not None and previous != type_:
            types[name] = None
            self._ambiguous.add(name)
        else:
            types[name] = type_

    def _forget(self, target: ast.AST) -> None:
        for n in ast.walk(target):
            if isinstance(n, ast.Name) and n.id in self.scope.local_names:
                self.scope.local_types[n.id] = None
                self._ambiguous.discard(n.id)

    def _assign_target(self, target: ast.expr, type_: str | None) -> None:
        if isinstance(target, ast.Name):
            if target.id in self.scope.local_names:
                self._bind(target.id, type_)
        elif isinstance(target, ast.Tuple | ast.List | ast.Starred):
            self._forget(target)
        else:  # attribute / subscript target: evaluate calls inside it
            self.visit(target)


    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == "super" and "super" not in self.scope.local_names:
            return  # transparent, see module docstring

        self.visit(node.func)
        self._visit_all(node.args)
        self._visit_all(kw.value for kw in node.keywords)

        resolved = self.resolver.resolve_call(self.scope, node)
        self._step += 1
        func = node.func
        self.calls.append(
            Call(
                step=self._step,
                caller_id=self.function_id,
                target=ast.unparse(func),
                resolved_target=resolved.target,
                category=resolved.category,
                line=func.end_lineno if isinstance(func, ast.Attribute) and func.end_lineno else node.lineno,
                control_flow=list(self._flow),
                args_text=_args_text(node),
            )
        )


    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        value_type = self.resolver.type_of(self.scope, node.value)
        for target in node.targets:
            self._assign_target(target, value_type)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        declared = self.resolver.index.resolve_type_text(ast.unparse(node.annotation), self.scope.module)
        value_type = declared
        if value_type is None and node.value is not None:
            value_type = self.resolver.type_of(self.scope, node.value)
        self._assign_target(node.target, value_type)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._assign_target(node.target, self.resolver.type_of(self.scope, node.value))


    def visit_If(self, node: ast.If) -> None:
        block_id = self._new_block("if")
        self.visit(node.test)
        self._if_arms(node, block_id, first=True)

    def _if_arms(self, node: ast.If, block_id: str, *, first: bool) -> None:
        kind = "if" if first else "elif"
        arm = ControlFlowBlock(type=kind, block_id=block_id, branch=kind, condition=ast.unparse(node.test))
        with self._arm(arm):
            if not first:  # an elif test is only evaluated once the previous tests failed
                self.visit(node.test)
            self._visit_all(node.body)

        orelse = node.orelse
        if not orelse:
            return
        # ``elif`` is an If node in ``orelse`` that starts at the same column as its parent.
        if len(orelse) == 1 and isinstance(orelse[0], ast.If) and orelse[0].col_offset == node.col_offset:
            self._if_arms(orelse[0], block_id, first=False)
        else:
            with self._arm(ControlFlowBlock(type="else", block_id=block_id, branch="else")):
                self._visit_all(orelse)

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        block_id = self._new_block("for")
        self.visit(node.iter)
        condition = f"{ast.unparse(node.target)} in {ast.unparse(node.iter)}"
        with self._arm(ControlFlowBlock(type="for", block_id=block_id, branch="for", condition=condition)):
            self._forget(node.target)
            self._visit_all(node.body)
        self._else_arm(node.orelse, block_id)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        block_id = self._new_block("while")
        arm = ControlFlowBlock(type="while", block_id=block_id, branch="while", condition=ast.unparse(node.test))
        with self._arm(arm):
            self.visit(node.test)  # evaluated on every iteration
            self._visit_all(node.body)
        self._else_arm(node.orelse, block_id)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        block_id = self._new_block("with")
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._forget(item.optional_vars)
        condition = ", ".join(ast.unparse(item) for item in node.items)
        with self._arm(ControlFlowBlock(type="with", block_id=block_id, branch="with", condition=condition)):
            self._visit_all(node.body)

    visit_AsyncWith = visit_With

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        block_id = self._new_block("try")
        with self._arm(ControlFlowBlock(type="try", block_id=block_id, branch="try")):
            self._visit_all(node.body)
        for handler in node.handlers:
            condition = ast.unparse(handler.type) if handler.type is not None else None
            branch = f"except {condition}" if condition else "except"
            with self._arm(ControlFlowBlock(type="except", block_id=block_id, branch=branch, condition=condition)):
                if handler.type is not None:
                    self.visit(handler.type)
                if handler.name:
                    self.scope.local_types[handler.name] = None
                self._visit_all(handler.body)
        self._else_arm(node.orelse, block_id)
        if node.finalbody:
            with self._arm(ControlFlowBlock(type="finally", block_id=block_id, branch="finally")):
                self._visit_all(node.finalbody)

    visit_TryStar = visit_Try

    def visit_Match(self, node: ast.Match) -> None:
        block_id = self._new_block("match")
        self.visit(node.subject)
        for position, case in enumerate(node.cases):
            pattern = ast.unparse(case.pattern)
            is_wildcard = (
                isinstance(case.pattern, ast.MatchAs)
                and case.pattern.pattern is None
                and case.pattern.name is None
                and case.guard is None
            )
            kind = "else" if is_wildcard else ("if" if position == 0 else "elif")
            condition = None if is_wildcard else pattern + (f" if {ast.unparse(case.guard)}" if case.guard else "")
            arm = ControlFlowBlock(type=kind, block_id=block_id, branch=f"case {pattern}", condition=condition)
            with self._arm(arm):
                if case.guard is not None:
                    self.visit(case.guard)
                self._visit_all(case.body)

    def _else_arm(self, body: list[ast.stmt], block_id: str) -> None:
        if body:
            with self._arm(ControlFlowBlock(type="else", block_id=block_id, branch="else")):
                self._visit_all(body)


    def visit_IfExp(self, node: ast.IfExp) -> None:
        block_id = self._new_block("ifexp")
        self.visit(node.test)
        with self._arm(ControlFlowBlock(type="if", block_id=block_id, branch="if", condition=ast.unparse(node.test))):
            self.visit(node.body)
        with self._arm(ControlFlowBlock(type="else", block_id=block_id, branch="else")):
            self.visit(node.orelse)

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp) -> None:
        generators = node.generators
        block_id = self._new_block("comp")
        self.visit(generators[0].iter)  # the first iterable is evaluated once, before looping
        names = {n.id for gen in generators for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
        condition = ", ".join(f"{ast.unparse(g.target)} in {ast.unparse(g.iter)}" for g in generators)
        elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        arm = ControlFlowBlock(type="for", block_id=block_id, branch="comprehension", condition=condition)
        with self._shadow(names), self._arm(arm):
            for position, gen in enumerate(generators):
                if position > 0:
                    self.visit(gen.iter)
                self._visit_all(gen.ifs)
            self._visit_all(elements)

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension
    visit_DictComp = _visit_comprehension

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_all(node.args.defaults)
        self._visit_all(d for d in node.args.kw_defaults if d is not None)
        with self._shadow({p.arg for p in _all_params(node.args)}):
            self.visit(node.body)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values, strict=True):  # key/value pairs are evaluated interleaved
            if key is not None:
                self.visit(key)
            self.visit(value)


    def _visit_nested_def(self, node: FuncNode) -> None:
        # Decorators and defaults run when the ``def`` statement executes - in this function.
        self._visit_all(node.decorator_list)
        self._visit_all(node.args.defaults)
        self._visit_all(d for d in node.args.kw_defaults if d is not None)
        self.nested.append(node)

    visit_FunctionDef = _visit_nested_def
    visit_AsyncFunctionDef = _visit_nested_def

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return  # nested classes are not analyzed (see module docstring)


def _args_text(node: ast.Call) -> str | None:
    parts = [ast.unparse(arg) for arg in node.args]
    for kw in node.keywords:
        value = ast.unparse(kw.value)
        parts.append(f"{kw.arg}={value}" if kw.arg else f"**{value}")
    return ", ".join(parts) or None
