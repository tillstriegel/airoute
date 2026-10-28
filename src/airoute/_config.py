"""Finite source configuration summaries. No application imports or code evaluation.

Only the syntax below is interpreted as data. Unknown names, effects, unbounded
iteration, and unsupported statements fail the entire summary.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from airoute._source import UNICODE_KEY_COLLISION, normalize_unicode, redact
from airoute._values import operation, sourced


@dataclass(frozen=True)
class _DefinitionRef:
    """Internal source identity; source tuples/lists never construct this type."""

    file: str
    symbol: str


class UnknownConfig(Exception):
    pass


class UnprovenEffects(UnknownConfig):
    def __init__(self, file, name, value):
        self.file, self.name, self.value = file, name, value


class Returned(Exception):
    def __init__(self, value):
        self.value = value


class Skipped(Exception):
    pass


class ConfigSummaries:
    CONTAINER_LIMIT = 4096
    TEXT_LIMIT = 200000
    ALLOCATION_LIMIT = 4_000_000
    TOTAL_ALLOCATION_LIMIT = 32_000_000

    def __init__(self, root: Path, sources: dict[str, str], dependencies: dict[str, dict]):
        self.root, self.sources, self.dependencies = root, sources, dependencies
        self.modules = {}
        self.cache = {}
        self.active = set()
        self.steps = 0
        self.refs = []
        self.summaries = {}
        self.module_files = {self.module(file): file for file in sources}
        self.allocation_remaining = self.ALLOCATION_LIMIT
        self.total_allocation_remaining = self.TOTAL_ALLOCATION_LIMIT
        self.invalid_globals = {}
        self.warnings = []
        self.trees = {}
        self.opaque_values = []
        self.potential_globals = {}
        self.callable_aliases = set()
        self.checked_effects = set()
        self.effect_nodes = {}
        self.initializer_candidates = {}

    def reserve_units(self, units):
        """Charge conservative allocation units before constructing a value."""
        if units > min(self.allocation_remaining, self.total_allocation_remaining):
            raise UnknownConfig()
        self.allocation_remaining -= units
        self.total_allocation_remaining -= units

    def reserve(self, *, items=0, text=0):
        if items > self.CONTAINER_LIMIT or text > self.TEXT_LIMIT:
            raise UnknownConfig()
        self.reserve_units(64 + items * 8 + text * 4)

    def reserve_value(self, value, depth=0, *, serialization=False):
        # Also bounds normalization, redaction and serialization before they
        # recursively allocate copies. No application objects are accepted.
        if depth > 32:
            raise UnknownConfig()
        if isinstance(value, str):
            self.reserve(text=len(value))
            if serialization:
                self.reserve_units(len(value) * 2)
        elif isinstance(value, (list, dict)):
            self.reserve(items=len(value))
            for item in value:
                self.reserve_value(item, depth + 1, serialization=serialization)
                if isinstance(value, dict):
                    self.reserve_value(value[item], depth + 1, serialization=serialization)
        elif value is None or isinstance(value, (int, float, bool)):
            self.reserve_units(32)
        else:
            raise UnknownConfig()

    @staticmethod
    def modified_globals(tree, known_values=None, opaque_values=(), *, node_cache=None):
        """Reject summaries whose initializer is not the final known value.

        Track module aliases, writes in module control flow, and helpers called
        at module scope. Unknown calls receiving a global can mutate that value.
        Computed/imported objects with visible function writes are also refused.
        """
        node_cache = {} if node_cache is None else node_cache

        def walk_nodes(node):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node not in node_cache:
                    node_cache[node] = tuple(ast.walk(node))
                return node_cache[node]
            return ast.walk(node)

        aliases, unsafe, writes = {}, set(), {}
        json_modules = {
            alias.asname or alias.name
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
            if alias.name == "json"
        }
        read_only = {"get", "items", "copy", "strip", "lower", "upper", "open", "resolve"}
        definitions = {
            n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        visited_helpers = set()

        def root_name(node):
            while isinstance(node, (ast.Subscript, ast.Attribute)):
                node = node.value
            return node.id if isinstance(node, ast.Name) else None

        def mutating_call(node):
            return (
                isinstance(node.func, ast.Attribute)
                and node.func.attr not in read_only
                and not (node.func.attr == "load" and root_name(node.func.value) in json_modules)
            )

        def walk(nodes, *, helper=False):
            for node in nodes:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if helper and isinstance(node, ast.Global):
                    unsafe.update(node.names)
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        name = root_name(target)
                        if name and not isinstance(target, ast.Name):
                            unsafe.add(name)
                        elif name and not helper:
                            writes[name] = writes.get(name, 0) + 1
                            if isinstance(node.value, ast.Name):
                                aliases.setdefault(name, set()).add(node.value.id)
                                aliases.setdefault(node.value.id, set()).add(name)
                    if isinstance(node, ast.AugAssign) and name:
                        unsafe.add(name)
                for child in walk_nodes(node):
                    if not isinstance(child, ast.Call):
                        continue
                    if mutating_call(child):
                        name = root_name(child.func.value)
                        if name:
                            unsafe.add(name)
                    elif isinstance(child.func, ast.Name):
                        name = child.func.id
                        if name in definitions and name not in visited_helpers:
                            visited_helpers.add(name)
                            walk(definitions[name].body, helper=True)
                # Walk writes nested in module branches/loops/try blocks.
                if not helper:
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt):
                            walk([child])
                else:
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.Global):
                            unsafe.update(child.names)
                        elif isinstance(child, ast.stmt):
                            walk([child], helper=True)

        walk(tree.body)
        unsafe.update(name for name, count in writes.items() if count > 1)
        computed = {
            target.id
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call)
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Name)
        }
        computed.update(
            alias.asname or alias.name.split(".")[0]
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        )
        # An exposed computed/imported object is not immutable if a function can
        # write it. Cache sentinels initialized to None are not computed objects.
        for function in definitions.values():
            nodes = list(walk_nodes(function))
            declared = {
                name for node in nodes if isinstance(node, ast.Global) for name in node.names
            }
            local = {
                node.id
                for node in nodes
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            } - declared
            local.update(
                arg.arg
                for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs
            )
            origins = {name: {name} for name in computed - local}
            for node in nodes:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and node.value.id in origins:
                            origins[target.id] = origins[node.value.id]
            for node in nodes:
                root = None
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if not isinstance(target, ast.Name) or target.id in declared:
                            unsafe.update(origins.get(root_name(target), set()))
                elif isinstance(node, ast.Call) and mutating_call(node):
                    root = root_name(node.func.value)
                if root:
                    unsafe.update(origins.get(root, set()))
        if known_values is None:
            return unsafe
        # Check argument effects only after the existing data interpreter has
        # produced a value. This distinguishes mutable aliases from scalar map
        # projections without trusting return annotations or method names.
        unknown = object()
        immutable_types = (str, int, float, bool, type(None))
        module_writes = {
            n.id
            for n in walk_nodes(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        shadowed = module_writes | set(definitions) | computed
        mutable = {
            name for name, value in known_values.items() if type(value) not in immutable_types
        }
        pending_aliases = list(mutable)
        while pending_aliases:
            for alias in aliases.get(pending_aliases.pop(), set()) - mutable:
                mutable.add(alias)
                known_values[alias] = known_values.get(next(iter(aliases[alias])), unknown)
                pending_aliases.append(alias)

        reads = {
            "dict": {"get", "items", "keys", "values", "copy"},
            "list": {"copy", "count", "index"},
            "str": {"strip", "lower", "upper"},
            "path": {"open", "resolve"},
        }
        pure_builtins = {
            "str",
            "int",
            "float",
            "bool",
            "list",
            "dict",
            "tuple",
            "set",
            "len",
            "isinstance",
        } - shadowed

        def nodes_in(body):
            pending = list(body)
            result = []
            while pending and len(result) <= 4096:
                node = pending.pop()
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
                ):
                    continue
                result.append(node)
                pending.extend(ast.iter_child_nodes(node))
            return result, bool(pending)

        def kind(value):
            return "path" if isinstance(value, Path) else type(value).__name__

        def shape(node, shapes):
            if isinstance(node, ast.Constant):
                value = node.value
            elif isinstance(node, ast.Name):
                value = shapes.get(node.id, unknown)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in pure_builtins
                and node.func.id not in shapes
                and node.func.id in {"dict", "list", "tuple", "set"}
                and node.args
                and not node.keywords
            ):
                value = shape(node.args[0], shapes)
            elif isinstance(node, ast.Subscript):
                container, key = shape(node.value, shapes), shape(node.slice, shapes)
                if type(container) is dict:
                    if key is not unknown and isinstance(key, (str, int, float, bool, type(None))):
                        value = container.get(key, unknown)
                    elif all(type(v) in immutable_types for v in container.values()):
                        value = None  # Type proof only; never an effective value.
                    else:
                        value = unknown
                else:
                    value = unknown
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
            ):
                receiver = shape(node.func.value, shapes)
                key = shape(node.args[0], shapes) if node.args else unknown
                default = shape(node.args[1], shapes) if len(node.args) > 1 else None
                if type(receiver) is dict:
                    if key is not unknown and isinstance(key, (str, int, float, bool, type(None))):
                        value = receiver.get(key, default)
                    elif all(type(v) in immutable_types for v in [*receiver.values(), default]):
                        value = None
                    else:
                        value = unknown
                else:
                    value = unknown
            else:
                value = unknown
            return unknown if any(value is opaque for opaque in opaque_values) else value

        def origins_in(node, origins, shapes):
            if node is None or type(shape(node, shapes)) in immutable_types:
                return set()
            if isinstance(node, ast.Name):
                return origins.get(node.id, set())
            return set().union(
                *(origins_in(child, origins, shapes) for child in ast.iter_child_nodes(node))
            )

        effect_steps = [40000]

        def check(body, origins, shapes, *, active=()):
            body_key = tuple(body)
            if body_key not in node_cache:
                node_cache[body_key] = frozenset(
                    item.id
                    for statement in body
                    for item in walk_nodes(statement)
                    if isinstance(item, ast.Name)
                )
            if not any(origins.get(name) for name in node_cache[body_key]):
                return set()
            if effect_steps[0] <= 0:
                return set(mutable)
            nodes, bounded = nodes_in(body)
            effect_steps[0] -= len(nodes)
            local_writes = {
                n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            }
            local_definitions = [
                n
                for statement in body
                for n in walk_nodes(statement)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            local_writes.update(n.name for n in local_definitions)
            all_origins = set().union(*origins.values()) if origins else set()
            if bounded or effect_steps[0] <= 0:
                return set(mutable)
            # A flow-insensitive union preserves aliases in branches and loops.
            # Copies retain nested aliases. Unknown returns can also alias args.
            assignments = [
                n
                for n in nodes
                if isinstance(
                    n,
                    (
                        ast.Assign,
                        ast.AnnAssign,
                        ast.NamedExpr,
                        ast.For,
                        ast.AsyncFor,
                        ast.comprehension,
                    ),
                )
            ]
            for _ in range(32):
                changed = False
                for node in assignments:
                    expression = (
                        node.iter
                        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension))
                        else node.value
                    )
                    found = origins_in(expression, origins, shapes)
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        for name in walk_nodes(target):
                            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                                if body is not tree.body or name.id not in known_values:
                                    current = shape(expression, shapes)
                                    if name.id in shapes and shapes[name.id] is not current:
                                        prior_shape = shapes[name.id]
                                        current = (
                                            None
                                            if type(prior_shape) in immutable_types
                                            and type(current) in immutable_types
                                            else unknown
                                        )
                                    shapes[name.id] = current
                                prior = origins.setdefault(name.id, set())
                                if not found <= prior:
                                    prior.update(found)
                                    changed = True
                if not changed:
                    break
            else:
                return all_origins
            affected = set()
            # A captured alias may be modified by a nested helper with no args.
            for definition in local_definitions:
                if isinstance(definition, ast.ClassDef):
                    affected.update(origins_in(definition, origins, shapes))
                elif len(active) >= 8:
                    affected.update(all_origins)
                else:
                    params = {
                        arg.arg
                        for arg in definition.args.posonlyargs
                        + definition.args.args
                        + definition.args.kwonlyargs
                    }
                    captured = {
                        name: values for name, values in origins.items() if name not in params
                    }
                    affected.update(
                        check(
                            definition.body,
                            captured,
                            shapes.copy(),
                            active=(*active, definition.name),
                        )
                    )
            for node in nodes:
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if not isinstance(target, ast.Name) or isinstance(node, ast.AugAssign):
                            affected.update(origins.get(root_name(target), set()))
                elif isinstance(node, ast.Call):
                    passed = set().union(
                        *(
                            origins_in(arg, origins, shapes)
                            for arg in [*node.args, *(k.value for k in node.keywords)]
                        )
                    )
                    receiver = origins_in(
                        node.func.value if isinstance(node.func, ast.Attribute) else node.func,
                        origins,
                        shapes,
                    )
                    if receiver and (
                        not isinstance(node.func, ast.Attribute)
                        or not all(
                            node.func.attr in reads.get(kind(shape(node.func.value, shapes)), set())
                            for name in receiver
                        )
                    ):
                        affected.update(receiver)
                    if not passed:
                        continue
                    name = node.func.id if isinstance(node.func, ast.Name) else None
                    if name in pure_builtins - local_writes and all(
                        kind(shape(arg, shapes)) in reads
                        for arg in node.args
                        if origins_in(arg, origins, shapes)
                    ):
                        continue
                    if (
                        name in definitions
                        and (body is tree.body or name not in local_writes)
                        and name not in module_writes
                        and not definitions[name].decorator_list
                    ):
                        # Seed every formal when an unpack is present. A proof
                        # must remain safe for every possible binding.
                        function = definitions[name]
                        params = (
                            function.args.posonlyargs
                            + function.args.args
                            + function.args.kwonlyargs
                        )
                        bindings = {arg.arg: set() for arg in params}
                        bound_shapes = shapes.copy()
                        if function.args.vararg:
                            bindings[function.args.vararg.arg] = set()
                        if function.args.kwarg:
                            bindings[function.args.kwarg.arg] = set()
                        if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                            k.arg is None for k in node.keywords
                        ):
                            bindings = {param: passed for param in bindings}
                            bound_shapes.update({param: unknown for param in bindings})
                        else:
                            positional = function.args.posonlyargs + function.args.args
                            for index, arg in enumerate(node.args):
                                param = (
                                    positional[index].arg
                                    if index < len(positional)
                                    else function.args.vararg.arg
                                    if function.args.vararg
                                    else None
                                )
                                if param:
                                    bound_shapes[param] = shape(arg, shapes)
                                    bindings[param] = bindings.get(param, set()) | origins_in(
                                        arg, origins, shapes
                                    )
                            for keyword in node.keywords:
                                param = (
                                    keyword.arg
                                    if keyword.arg in bindings
                                    else function.args.kwarg.arg
                                    if function.args.kwarg
                                    else None
                                )
                                if param:
                                    bound_shapes[param] = shape(keyword.value, shapes)
                                    bindings[param] = bindings.get(param, set()) | origins_in(
                                        keyword.value, origins, shapes
                                    )
                        if name in active or len(active) >= 8:
                            affected.update(passed)
                        else:
                            affected.update(
                                check(function.body, bindings, bound_shapes, active=(*active, name))
                            )
                    else:
                        affected.update(passed)
            return affected

        for function in definitions.values():
            nodes = list(walk_nodes(function))
            declared = {
                name for node in nodes if isinstance(node, ast.Global) for name in node.names
            }
            local = {
                node.id
                for node in nodes
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            } - declared
            local.update(
                arg.arg
                for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs
            )
            origins = {name: {name} for name in mutable - local}
            shapes = {name: value for name, value in known_values.items() if name not in local}
            positional = function.args.posonlyargs + function.args.args
            defaults = (
                list(zip(positional[-len(function.args.defaults) :], function.args.defaults))
                if function.args.defaults
                else []
            )
            defaults.extend(
                (arg, value)
                for arg, value in zip(function.args.kwonlyargs, function.args.kw_defaults)
                if value is not None
            )
            for param, default in defaults:
                origins[param.arg] = origins_in(default, origins, shapes)
                shapes[param.arg] = shape(default, shapes)
            unsafe.update(check(function.body, origins, shapes))
            for node in nodes:
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Name) and target.id in declared:
                            unsafe.update(origins.get(target.id, set()))
        unsafe.update(check(tree.body, {name: {name} for name in mutable}, known_values.copy()))
        pending = list(unsafe)
        while pending:
            for alias in aliases.get(pending.pop(), set()) - unsafe:
                unsafe.add(alias)
                pending.append(alias)
        return unsafe

    def immutable(self, file, name):
        self.index(file)
        if name in self.invalid_globals[file]:
            return False
        if name in self.argument_candidates(file):
            summary = self.resolve(file, name)
            if summary is None and (file, name) not in self.callable_aliases:
                return False
        return name not in self.invalid_globals[file]

    @staticmethod
    def module(file):
        return file.removesuffix(".py").replace("/", ".").removesuffix(".__init__")

    def index(self, file):
        if file not in self.modules:
            tree = ast.parse(self.sources[file])
            self.trees[file] = tree
            self.invalid_globals[file] = self.modified_globals(tree, node_cache=self.effect_nodes)
            names, imports = {}, {}
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names[node.name] = node
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Name):
                            names[target.id] = node
                elif isinstance(node, ast.ImportFrom):
                    base = self.module(file).split(".") + (
                        ["__init__"] if Path(file).stem == "__init__" else []
                    )
                    module = (
                        ".".join(base[: -node.level] + [node.module or ""])
                        if node.level
                        else node.module or ""
                    )
                    for alias in node.names:
                        imports[alias.asname or alias.name] = (module.rstrip("."), alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        imports[alias.asname or alias.name.split(".")[0]] = (alias.name, "")
            self.modules[file] = (names, imports)
        return self.modules[file]

    def computed_names(self, file):
        names, _ = self.index(file)
        return [
            name
            for name, node in names.items()
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call)
        ]

    def resolve(self, file, name):
        if (file, name) in self.summaries:
            return self.summaries[(file, name)]
        self.cache, self.active = {}, set()
        self.steps, self.refs = 0, []
        self.opaque_values = []
        self.allocation_remaining = self.ALLOCATION_LIMIT
        try:
            candidate_key = None
            try:
                value = self.global_value(file, name)
            except UnprovenEffects as effect:
                value = effect.value
                candidate_key = (effect.file, effect.name)
            if isinstance(value, _DefinitionRef):
                raise UnknownConfig()
            self.reserve_value(value)
            value, unpaired = normalize_unicode(value)
            self.reserve_value(value)
            value = redact(value)
            self.reserve_value(value)
            # Allow for JSON escaping before allocating its serialized output.
            self.reserve_value(value, serialization=True)
            serialized = json.dumps(value, allow_nan=False)
            source_file, source_name = candidate_key or (file, name)
            node = self.index(source_file)[0].get(source_name)
            result = sourced(
                value,
                {"file": source_file, "line": node.lineno if node else 1, "symbol": source_name},
            )
            if unpaired or UNICODE_KEY_COLLISION in serialized:
                note = f"Computed configuration {file}:{name} has unpaired Unicode or colliding normalized keys; fixture review is required."
                result["unicode_issue"] = True
                self.warnings.append(note)
            result["references"] = list(
                {(r["file"], r["line"], r.get("symbol", "")): r for r in self.refs}.values()
            )
            if candidate_key:
                # Initializer observations remain useful, but never become an
                # effective value after unproven runtime effects.
                self.initializer_candidates[candidate_key] = operation(
                    "choice",
                    alternatives=[
                        {
                            "condition": "Source initializer before unresolved runtime effects; not an effective value",
                            "value": result,
                        },
                        {
                            "condition": "Runtime effects may replace the initializer",
                            "value": operation("unknown"),
                        },
                    ],
                )
                self.summaries[(file, name)] = None
                return None
            self.summaries[(file, name)] = result
            return result
        except (
            UnknownConfig,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            RecursionError,
            OSError,
        ):
            self.summaries[(file, name)] = None
            return None

    def candidates(self, file, name):
        """Conditional initializer observations; resolve() still refuses replay."""
        self.resolve(file, name)
        result = self.initializer_candidates.get((file, name))
        imported = self.index(file)[1].get(name)
        if result is None and imported:
            target = self.module_files.get(imported[0])
            if target:
                result = self.initializer_candidates.get((target, imported[1]))
        return result

    def argument_candidates(self, file):
        if file not in self.potential_globals:
            names, imports = self.index(file)
            self.potential_globals[file] = self.modified_globals(
                self.trees[file],
                {name: object() for name in names.keys() | imports.keys()},
                node_cache=self.effect_nodes,
            )
        return self.potential_globals[file]

    def check_argument_effects(self, file, name, value):
        if isinstance(value, _DefinitionRef):
            self.callable_aliases.add((file, name))
            return
        if (file, name) in self.checked_effects or name not in self.argument_candidates(file):
            return
        if name in self.modified_globals(
            self.trees[file], {name: value}, self.opaque_values, node_cache=self.effect_nodes
        ):
            self.invalid_globals[file].add(name)
            raise UnprovenEffects(file, name, value)
        self.checked_effects.add((file, name))

    def qualified_name(self, file, name):
        head, _, tail = name.partition(".")
        imported = self.index(file)[1].get(head)
        if imported and head in self.invalid_globals[file]:
            raise UnknownConfig()
        if not imported or head in self.index(file)[0]:
            return name
        return ".".join(part for part in (*imported, tail) if part)

    def tick(self):
        self.steps += 1
        if self.steps > 40000:
            raise UnknownConfig()

    def global_value(self, file, name):
        self.tick()
        key = (file, name)
        if key in self.cache:
            return self.cache[key]
        if key in self.active:
            raise UnknownConfig()
        names, imports = self.index(file)
        if name in self.invalid_globals[file]:
            raise UnknownConfig()
        if name in imports:
            module, symbol = imports[name]
            target = self.module_files.get(module)
            if target:
                value = self.global_value(target, symbol)
                self.check_argument_effects(file, name, value)
                return value
            raise UnknownConfig()
        node = names.get(name)
        if node is None:
            raise UnknownConfig()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return _DefinitionRef(file, name)
        self.active.add(key)
        try:
            value = self.expr(node.value, file, {})
            self.check_argument_effects(file, name, value)
            self.cache[key] = value
            return value
        finally:
            self.active.remove(key)

    def expr(self, node, file, env):
        self.tick()
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                self.reserve(text=len(node.value))
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "__file__":
                return self.root / file
            return env[node.id] if node.id in env else self.global_value(file, node.id)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            self.reserve(items=len(node.elts))
            return [self.expr(n, file, env) for n in node.elts]
        if isinstance(node, ast.Dict):
            self.reserve(items=len(node.keys))
            result = {}
            for key, value in zip(node.keys, node.values):
                if key is None:
                    expanded = self.expr(value, file, env)
                    self.reserve(items=len(result) + len(expanded))
                    result.update(expanded)
                else:
                    result[self.expr(key, file, env)] = self.expr(value, file, env)
            return result
        if isinstance(node, ast.Attribute):
            value = self.expr(node.value, file, env)
            if isinstance(value, Path) and node.attr == "parent":
                return value.parent
            if isinstance(value, dict) and node.attr in value:
                return value[node.attr]
            raise UnknownConfig()
        if isinstance(node, ast.Subscript):
            return self.expr(node.value, file, env)[self.expr(node.slice, file, env)]
        if isinstance(node, ast.IfExp):
            return self.expr(
                node.body if self.expr(node.test, file, env) else node.orelse, file, env
            )
        if isinstance(node, ast.BoolOp):
            value = self.expr(node.values[0], file, env)
            for child in node.values[1:]:
                if (
                    isinstance(node.op, ast.Or)
                    and value
                    or isinstance(node.op, ast.And)
                    and not value
                ):
                    return value
                value = self.expr(child, file, env)
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not self.expr(node.operand, file, env)
        if isinstance(node, ast.Compare):
            left = self.expr(node.left, file, env)
            for op, child in zip(node.ops, node.comparators):
                right = self.expr(child, file, env)
                if isinstance(op, ast.Is):
                    answer = left is right
                elif isinstance(op, ast.IsNot):
                    answer = left is not right
                elif isinstance(op, ast.Eq):
                    answer = left == right
                elif isinstance(op, ast.NotEq):
                    answer = left != right
                elif isinstance(op, ast.In):
                    answer = left in right
                elif isinstance(op, ast.NotIn):
                    answer = left not in right
                else:
                    raise UnknownConfig()
                if not answer:
                    return False
                left = right
            return True
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left, file, env), self.expr(node.right, file, env)
            if isinstance(node.op, ast.Div) and isinstance(left, Path) and isinstance(right, str):
                return left / right
            if (
                isinstance(node.op, ast.BitOr)
                and isinstance(left, dict)
                and isinstance(right, dict)
            ):
                self.reserve(items=len(left) + len(right))
                return left | right
            raise UnknownConfig()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            results = []

            def walk(index, bindings):
                if index == len(node.generators):
                    self.reserve(items=len(results) + 1)
                    results.append(
                        (self.expr(node.key, file, bindings), self.expr(node.value, file, bindings))
                        if isinstance(node, ast.DictComp)
                        else self.expr(node.elt, file, bindings)
                    )
                    return
                gen = node.generators[index]
                for value in self.finite(self.expr(gen.iter, file, bindings)):
                    self.reserve(items=len(bindings))
                    local = dict(bindings)
                    self.bind(gen.target, value, local)
                    if all(self.expr(test, file, local) for test in gen.ifs):
                        walk(index + 1, local)

            walk(0, dict(env))
            self.reserve(items=len(results))
            return dict(results) if isinstance(node, ast.DictComp) else results
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            qualified = self.qualified_name(file, name)
            if qualified == "dataclasses.field":
                factory = next(
                    (
                        kw.value.id
                        for kw in node.keywords
                        if kw.arg == "default_factory" and isinstance(kw.value, ast.Name)
                    ),
                    None,
                )
                if factory == "dict":
                    return {}
                if factory in {"list", "tuple", "set"}:
                    return []
                raise UnknownConfig()
            unshadowed = (
                name not in env
                and name not in self.index(file)[0]
                and name not in self.index(file)[1]
            )
            if name == "isinstance" and unshadowed and len(node.args) == 2:
                allowed = {
                    "str": str,
                    "dict": dict,
                    "list": list,
                    "tuple": list,
                    "set": list,
                    "int": int,
                    "bool": bool,
                    "float": float,
                }
                types = node.args[1].elts if isinstance(node.args[1], ast.Tuple) else [node.args[1]]
                if not all(isinstance(n, ast.Name) and n.id in allowed for n in types):
                    raise UnknownConfig()
                return isinstance(
                    self.expr(node.args[0], file, env), tuple(allowed[n.id] for n in types)
                )
            self.reserve(items=len(node.args) + len(node.keywords))
            args = [self.expr(n, file, env) for n in node.args]
            kwargs = {}
            for kw in node.keywords:
                if kw.arg is None:
                    kwargs.update(self.expr(kw.value, file, env))
                else:
                    kwargs[kw.arg] = self.expr(kw.value, file, env)
            if qualified == "pathlib.Path" and args:
                return Path(args[0])
            if qualified == "json.load" and args and isinstance(args[0], Path):
                asset = args[0]
                if not asset.is_absolute():
                    asset = self.root / Path(file).parent / asset
                relative = asset.relative_to(self.root).as_posix()
                expected = self.dependencies.get(file, {}).get(relative)
                if (
                    not expected
                    or asset.suffix != ".json"
                    or asset.stat().st_size > 200000
                    or any(p.is_symlink() for p in [asset, *asset.parents])
                ):
                    raise UnknownConfig()
                size = asset.stat().st_size
                self.reserve_units(size * 64)
                with asset.open("rb") as handle:
                    data = handle.read(min(size + 1, 200001))
                if hashlib.sha256(data).hexdigest() != expected:
                    raise UnknownConfig()
                self.refs.append({"file": relative, "line": 1})
                # The 200 KB source cap plus this worst-case reservation bounds
                # the decoder before it allocates nested Python objects.
                parsed = json.loads(data)
                self.reserve_value(parsed)
                return parsed
            builtins = {
                "str": str,
                "int": int,
                "float": float,
                "bool": bool,
                "list": list,
                "tuple": list,
                "set": list,
                "dict": dict,
            }
            if name in builtins and unshadowed:
                if name in {"list", "tuple", "set", "dict"}:
                    if args and not isinstance(args[0], (str, list, tuple, dict)):
                        raise UnknownConfig()
                    self.reserve(items=(len(args[0]) if args else 0) + len(kwargs))
                elif name == "str":
                    original = args[0] if args else ""
                    if isinstance(original, str):
                        size = len(original)
                    elif isinstance(original, bool):
                        size = 5
                    elif isinstance(original, int):
                        size = original.bit_length() * 30103 // 100000 + 2
                    elif original is None or isinstance(original, (float, bool)):
                        size = 32
                    else:
                        raise UnknownConfig()
                    self.reserve(text=size)
                else:
                    self.reserve_units(
                        64 + (len(args[0]) * 4 if args and isinstance(args[0], str) else 0)
                    )
                return builtins[name](*args, **kwargs)
            if name == "vars" and unshadowed and len(args) == 1 and isinstance(args[0], dict):
                self.reserve(items=len(args[0]))
                return dict(args[0])
            if isinstance(node.func, ast.Attribute):
                receiver = self.expr(node.func.value, file, env)
                method = node.func.attr
                if isinstance(receiver, Path) and method in {"resolve", "open"}:
                    return receiver
                if isinstance(receiver, dict):
                    if method == "get":
                        return receiver.get(*args)
                    if method == "items":
                        self.reserve(items=len(receiver))
                        self.reserve_units(len(receiver) * 80)
                        return list(receiver.items())
                    if method == "copy":
                        self.reserve(items=len(receiver))
                        return dict(receiver)
                if (
                    isinstance(receiver, str)
                    and method in {"strip", "lower", "upper"}
                    and not args
                    and not kwargs
                ):
                    self.reserve(text=len(receiver) * 3)
                    return {"strip": str.strip, "lower": str.lower, "upper": str.upper}[method](
                        receiver
                    )
            ref = self.expr(node.func, file, env)
            if not isinstance(ref, _DefinitionRef):
                raise UnknownConfig()
            target_file, symbol = ref.file, ref.symbol
            definition = self.index(target_file)[0][symbol]
            self.refs.append({"file": target_file, "line": definition.lineno, "symbol": symbol})
            if isinstance(definition, ast.ClassDef):
                if (
                    any(
                        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and n.name in {"__init__", "__post_init__"}
                        for n in definition.body
                    )
                    or not any(
                        self.qualified_name(
                            target_file, ast.unparse(d.func if isinstance(d, ast.Call) else d)
                        )
                        == "dataclasses.dataclass"
                        for d in definition.decorator_list
                    )
                    or definition.bases
                    or len(definition.decorator_list) != 1
                ):
                    raise UnknownConfig()
                fields = [
                    n
                    for n in definition.body
                    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                ]
                self.reserve(items=len(fields) + len(args) + len(kwargs))
                result = {
                    n.target.id: self.expr(n.value, target_file, {})
                    for n in fields
                    if n.value is not None
                }
                result.update(dict(zip([n.target.id for n in fields], args)))
                result.update(kwargs)
                self.opaque_values.append(result)
                return result
            if isinstance(definition, ast.AsyncFunctionDef) or any(
                self.qualified_name(
                    target_file, ast.unparse(d.func if isinstance(d, ast.Call) else d)
                )
                not in {"functools.cache", "functools.lru_cache"}
                for d in definition.decorator_list
            ):
                raise UnknownConfig()
            params = [
                n.arg
                for n in definition.args.posonlyargs
                + definition.args.args
                + definition.args.kwonlyargs
            ]
            self.reserve(items=len(params) + len(kwargs))
            local = dict(zip(params, args))
            local.update(kwargs)
            for param, default in zip(
                definition.args.args[-len(definition.args.defaults) :]
                if definition.args.defaults
                else [],
                definition.args.defaults,
            ):
                if param.arg not in local:
                    local[param.arg] = self.expr(default, target_file, {})
            try:
                self.walk(definition.body, target_file, local)
            except Returned as result:
                return result.value
            return None
        raise UnknownConfig()

    def finite(self, value):
        if not isinstance(value, (list, tuple, dict)) or len(value) > 512:
            raise UnknownConfig()
        return value

    def bind(self, target, value, env):
        if isinstance(target, ast.Name):
            self.reserve(items=len(env) + (target.id not in env))
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for n, v in zip(target.elts, value):
                self.bind(n, v, env)
        elif isinstance(target, ast.Subscript):
            container = self.expr(target.value, env["__file_context__"], env)
            self.reserve(items=len(container) + 1)
            container[self.expr(target.slice, env["__file_context__"], env)] = value
        else:
            raise UnknownConfig()

    def walk(self, body, file, env):
        env["__file_context__"] = file
        for node in body:
            self.tick()
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = self.expr(node.value, file, env)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self.bind(target, value, env)
            elif isinstance(node, ast.Return):
                raise Returned(self.expr(node.value, file, env))
            elif isinstance(node, ast.If):
                self.walk(node.body if self.expr(node.test, file, env) else node.orelse, file, env)
            elif isinstance(node, ast.For):
                for item in self.finite(self.expr(node.iter, file, env)):
                    self.bind(node.target, item, env)
                    try:
                        self.walk(node.body, file, env)
                    except Skipped:
                        continue
                if node.orelse:
                    self.walk(node.orelse, file, env)
            elif isinstance(node, ast.Continue):
                raise Skipped()
            elif isinstance(node, ast.With):
                for item in node.items:
                    if not isinstance(item.optional_vars, ast.Name):
                        raise UnknownConfig()
                    env[item.optional_vars.id] = self.expr(item.context_expr, file, env)
                self.walk(node.body, file, env)
            elif isinstance(node, ast.Try):
                try:
                    self.walk(node.body, file, env)
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    allowed = {
                        "ValueError": ValueError,
                        "TypeError": TypeError,
                        "KeyError": KeyError,
                        "IndexError": IndexError,
                    }
                    for handler in node.handlers:
                        kinds = (
                            handler.type.elts
                            if isinstance(handler.type, ast.Tuple)
                            else [handler.type]
                        )
                        if all(
                            isinstance(kind, ast.Name) and kind.id in allowed for kind in kinds
                        ) and isinstance(error, tuple(allowed[kind.id] for kind in kinds)):
                            self.walk(handler.body, file, env)
                            break
                    else:
                        raise UnknownConfig() from error
                else:
                    self.walk(node.orelse, file, env)
                finally:
                    self.walk(node.finalbody, file, env)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                pass
            elif isinstance(node, ast.Global):
                for name in node.names:
                    env[name] = self.global_value(file, name)
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
            ):
                call = node.value
                receiver = self.expr(call.func.value, file, env)
                if (
                    isinstance(receiver, list)
                    and call.func.attr in {"append", "extend"}
                    and len(call.args) == 1
                ):
                    value = self.expr(call.args[0], file, env)
                    if call.func.attr == "append":
                        self.reserve(items=len(receiver) + 1)
                        receiver.append(value)
                    else:
                        self.finite(value)
                        self.reserve(items=len(receiver) + len(value))
                        receiver.extend(value)
                    if len(receiver) > 512:
                        raise UnknownConfig()
                else:
                    raise UnknownConfig()
            else:
                raise UnknownConfig()
