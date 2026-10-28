"""Source fragments for inspection only. These never feed request replay."""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path

from airoute._source import (
    TOKEN,
    is_dynamic,
    normalize_unicode,
    placeholder,
    redact,
    stable_id,
    substitute,
)
from airoute._values import TAG, materialize, raw, sourced
from airoute.models import PromptComponent
from airoute._fragment_parts import bind_parts, render_parts

INSTRUCTION_NAME = re.compile(
    r"(?:SYSTEM.*(?:MESSAGE|PROMPT)|RUNTIME_CONTEXT.*TEMPLATE|CONTEXT_MESSAGE|(?:^|_)(?:PROMPT|INSTRUCTIONS?|GUIDANCE)(?:$|_))",
    re.I,
)
MAX_COMPONENTS = 2048
MAX_TEXT = 200_000


def _source_hole(node):
    # Redact before identifier cleanup; cleanup would hide credential prefixes.
    return placeholder("source_" + redact(ast.unparse(node))[:80])


def _value_fits(value):
    pending = [(value, 0)]
    remaining = 4096
    chars = 0
    while pending:
        item, depth = pending.pop()
        remaining -= 1
        if isinstance(item, str):
            chars += len(item)
        elif isinstance(item, int) and item.bit_length() > 2048:
            # Stay below Python's minimum configurable decimal conversion bound.
            return False
        elif isinstance(item, (dict, list)):
            if len(item) > remaining:
                return False
            pending.extend(
                (child, depth + 1) for child in (item.values() if isinstance(item, dict) else item)
            )
        if remaining < 0 or depth > 32 or chars > MAX_TEXT * 2:
            return False
    return True


class PromptCollector:
    """Use values already read by the frontend, without evaluating more source."""

    def __init__(self, file: str, tree: ast.Module):
        self.file = file
        self.components: dict[str, dict] = {}
        self.definitions: dict[tuple[str, str], list[ast.AST]] = {}
        self.assets: dict[int, str] = {}
        self.parents: dict[int, ast.AST] = {}
        self.bounded = False
        self.semantic_helpers: set[str] = set()
        self.semantic_functions: set[str] = set()
        self.shadowed: dict[str, set[str]] = {}
        self.symbols: dict[int, str] = {}
        self.binding_text: dict[int, str] = {}
        self.functions: dict[str, ast.AST] = {}
        self.returns: dict[str, list[ast.AST]] = {}
        self.node_scopes: dict[int, str] = {}
        self.node_conditions: dict[int, list[str]] = {}
        self.mutations: dict[tuple[str, str], list[ast.AST]] = {}
        self.source_budget = 40_000
        self.source_seen: set[tuple] = set()
        self.source_active: set[tuple] = set()
        self.imports = {}
        self.invalidated = set()

        remaining = 100_000

        def index(node, symbol="<module>", depth=0, conditions=()):
            nonlocal remaining
            remaining -= 1
            if remaining < 0 or depth > 64:
                self.bounded = True
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbol = node.name if symbol == "<module>" else symbol + "." + node.name
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.functions[symbol] = node
                    self.shadowed[symbol] = {
                        arg.arg
                        for arg in [
                            *node.args.posonlyargs,
                            *node.args.args,
                            *node.args.kwonlyargs,
                            *([node.args.vararg] if node.args.vararg else []),
                            *([node.args.kwarg] if node.args.kwarg else []),
                        ]
                    }
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and node.value is not None:
                        self.definitions.setdefault((symbol, target.id), []).append(node.value)
                        self.symbols[id(node.value)] = symbol
                        self.shadowed.setdefault(symbol, set()).add(target.id)
                    elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                        self.mutations.setdefault((symbol, target.value.id), []).append(node.value)
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                self.invalidated.add((symbol, node.target.id))
                self.shadowed.setdefault(symbol, set()).add(node.target.id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"append", "extend", "insert"} and isinstance(
                    node.func.value, ast.Name
                ):
                    self.mutations.setdefault((symbol, node.func.value.id), []).extend(
                        node.args[1:] if node.func.attr == "insert" else node.args
                    )
            if isinstance(node, (ast.For, ast.AsyncFor)):
                self.shadowed.setdefault(symbol, set()).update(
                    child.id for child in ast.walk(node.target) if isinstance(child, ast.Name)
                )
            self.node_scopes[id(node)] = symbol
            self.node_conditions[id(node)] = list(conditions)
            if isinstance(node, ast.Return) and node.value is not None:
                self.returns.setdefault(symbol, []).append(node.value)
            continuations = {}
            for _, statements in ast.iter_fields(node):
                if not isinstance(statements, list) or not statements or not all(isinstance(s, ast.stmt) for s in statements):
                    continue
                guards = []
                for statement in statements:
                    continuations[id(statement)] = list(guards)
                    if isinstance(statement, ast.If) and not statement.orelse and len(statement.body) == 1 and isinstance(statement.body[0], ast.Return):
                        guards.append("not (" + ast.unparse(statement.test)[:300] + ")")
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node
                branch = (*conditions, *continuations.get(id(child), []))
                if isinstance(node, ast.If):
                    if child in node.body:
                        branch = (*conditions, ast.unparse(node.test)[:300])
                    elif child in node.orelse:
                        branch = (*conditions, "not (" + ast.unparse(node.test)[:300] + ")")
                elif isinstance(node, ast.IfExp) and child in (node.body, node.orelse):
                    test = ast.unparse(node.test)[:300]
                    branch = (*conditions, test if child is node.body else "not (" + test + ")")
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)) and child in node.body:
                    test = node.iter if isinstance(node, (ast.For, ast.AsyncFor)) else node.test
                    branch = (*conditions, "loop: " + ast.unparse(test)[:300])
                index(child, symbol, depth + 1, branch)

        index(tree)
        from airoute._prompt_order import python_order

        self.order_events = python_order(self)
        helper_budget = 100_000
        for number, node in enumerate(ast.walk(tree)):
            if number >= 100_000:
                self.bounded = True
                break
            if isinstance(node, ast.Dict):
                fields = {
                    k.value: v
                    for k, v in zip(node.keys, node.values)
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
                for key in ("content", "system_message", "instructions"):
                    role = fields.get("role")
                    if key in fields and (
                        key != "content"
                        or isinstance(role, ast.Constant)
                        and role.value in {"system", "developer"}
                    ):
                        for call in ast.walk(fields[key]):
                            helper_budget -= 1
                            if helper_budget < 0:
                                self.bounded = True
                                break
                            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                                self.semantic_helpers.add(call.func.id)

    def definition(self, node, symbol, seen=None, text=None):
        seen = set() if seen is None else seen
        if len(seen) >= 16 or id(node) in seen:
            return node
        seen.add(id(node))
        if isinstance(node, ast.Name):
            candidates = self.source_definitions(node.id, symbol) or []
            prior = [
                item
                for item in candidates
                if self.symbols[id(item)] != symbol or item.lineno <= node.lineno
            ]
            if prior:
                matches = [item for item in prior if self.binding_text.get(id(item)) == text]
                if len(matches) == 1:
                    target = matches[0]
                    return self.definition(target, self.symbols[id(target)], seen, text)
                if len(prior) == 1:
                    target = prior[0]
                    return self.definition(target, self.symbols[id(target)], seen, text)
        return node

    def ref(self, node, symbol):
        return {"file": self.file, "line": node.lineno, "symbol": symbol}

    def order_for(self, node):
        for _ in range(10):
            if node is None or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                break
            if id(node) in self.order_events:
                return self.order_events[id(node)]
            node = self.parents.get(id(node))
        return []

    def within_bound(self, value):
        fits = _value_fits(value)
        self.bounded |= not fits
        return fits

    def local_function(self, name, symbol):
        owner = symbol
        while owner and owner != "<module>":
            if name in self.shadowed.get(owner, set()):
                return None
            key = owner + "." + name
            if key in self.functions:
                return key
            owner = owner.rpartition(".")[0]
        if name in self.shadowed.get("<module>", set()):
            return None
        return name if name in self.functions else None

    def source_definitions(self, name, symbol):
        owner = symbol
        while owner and owner != "<module>":
            definitions = self.definitions.get((owner, name))
            if definitions:
                return definitions
            if name in self.shadowed.get(owner, set()):
                return None
            owner = owner.rpartition(".")[0]
        return self.definitions.get(("<module>", name), [])

    def scoped_runtime_name(self, node):
        owner = self.parents.get(id(node))
        for _ in range(64):
            if owner is None or isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                break
            if isinstance(owner, ast.Lambda):
                args = owner.args
                if node.id in {
                    arg.arg
                    for arg in [
                        *args.posonlyargs,
                        *args.args,
                        *args.kwonlyargs,
                        *([args.vararg] if args.vararg else []),
                        *([args.kwarg] if args.kwarg else []),
                    ]
                }:
                    return True
            if isinstance(owner, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                if any(
                    node.id == child.id
                    for generator in owner.generators
                    for child in ast.walk(generator.target)
                    if isinstance(child, ast.Name)
                ):
                    return True
            owner = self.parents.get(id(owner))
        return False

    def scaffold(self, node, symbol, seen=(), depth=0):
        """Read string syntax only; calls and formatted values remain explicit holes."""
        self.source_budget -= 1
        if self.source_budget < 0 or depth > 16 or id(node) in seen:
            self.bounded = True
            return placeholder("source_bound"), 0
        seen = (*seen, id(node))

        def read(child):
            return self.scaffold(child, symbol, seen, depth + 1)

        def retain(text, literal_chars):
            if len(text) > MAX_TEXT:
                self.bounded = True
                marker = placeholder("source_text_bound")
                text = text[: MAX_TEXT - len(marker)] + marker
                literal_chars = min(literal_chars, len(TOKEN.sub("", text)))
            return text, literal_chars

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value, len(node.value)
        if isinstance(node, ast.Name):
            if self.scoped_runtime_name(node):
                return _source_hole(node), 0
            definitions = self.source_definitions(node.id, symbol)
            if definitions and len(definitions) == 1:
                target = definitions[0]
                text, literal_chars = self.scaffold(
                    target, self.symbols[id(target)], seen, depth + 1
                )
                return (text, literal_chars) if literal_chars else (_source_hole(node), 0)
        if isinstance(node, ast.JoinedStr):
            parts = [
                read(part) if isinstance(part, ast.Constant) else (_source_hole(part.value), 0)
                for part in node.values
            ]
            return retain("".join(part[0] for part in parts), sum(part[1] for part in parts))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = read(node.left), read(node.right)
            return retain(left[0] + right[0], left[1] + right[1])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            parts = self.helper_parts(node, symbol)
            text, literal_chars, bounded = render_parts(parts)
            self.bounded |= bounded
            return text, literal_chars
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"strip", "lstrip", "rstrip"}:
                text, literal_chars = read(node.func.value)
                if not node.args and not node.keywords and not is_dynamic(text):
                    text = {"strip": str.strip, "lstrip": str.lstrip, "rstrip": str.rstrip}[
                        node.func.attr
                    ](text)
                    literal_chars = len(text)
                return text, literal_chars
            if node.func.attr == "format":
                template, _ = read(node.func.value)
                if not is_dynamic(template):
                    try:
                        fields = list(string.Formatter().parse(template))
                        return "".join(
                            literal
                            + (placeholder("source_" + redact(field)) if field is not None else "")
                            for literal, field, _, _ in fields
                        ), sum(len(f[0]) for f in fields)
                    except ValueError:
                        pass
        return _source_hole(node), 0

    def helper_parts(self, node, symbol, parameters=(), seen=()):
        """Read a small string-return wrapper, with syntax-proven parameter slots."""
        if node is None:
            return []
        self.source_budget -= 1
        if id(node) in seen:
            return [{"hole":"recursive_helper"}]
        if self.source_budget < 0 or len(seen) > 16:
            self.bounded = True
            return [{"hole":"helper_bound"}]
        seen = (*seen, id(node))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if len(node.value) > MAX_TEXT:
                self.bounded = True
                return [node.value[:MAX_TEXT], {"hole":"source_text_bound"}]
            return [node.value]
        if isinstance(node, ast.Constant):
            return [{"hole":"non_string_literal"}]
        if isinstance(node, ast.Name):
            definitions = self.source_definitions(node.id, symbol)
            if definitions and len(definitions) == 1:
                target = definitions[0]
                return self.helper_parts(target, self.symbols[id(target)], parameters, seen)
            if definitions is None and node.id in parameters and (symbol, node.id) not in self.invalidated:
                return [{"parameter":node.id}]
            if definitions == [] and node.id in self.imports:
                return [{"binding":node.id}]
        if isinstance(node, ast.JoinedStr):
            parts = []
            for child in node.values:
                if isinstance(child, ast.Constant):
                    parts.append(child.value[:MAX_TEXT])
                elif isinstance(child.value, ast.Name) and child.conversion == -1 and child.format_spec is None:
                    parts.extend(self.helper_parts(child.value, symbol, parameters, seen))
                else:
                    parts.append(self.helper_hole(child.value))
            return parts
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.helper_parts(node.left, symbol, parameters, seen) + self.helper_parts(node.right, symbol, parameters, seen)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            target = self.local_function(node.func.id, symbol)
            imported = self.source_definitions(node.func.id, symbol) == [] and node.func.id in self.imports
            returned = self.returns.get(target, [])
            if target and (len(returned) != 1 or not isinstance(returned[0], (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Name))):
                target = None
            if target or imported:
                args = [] if any(isinstance(arg, ast.Starred) for arg in node.args) else [self.helper_parts(arg, symbol, parameters, seen) for arg in node.args[:32]]
                keywords = {kw.arg:self.helper_parts(kw.value, symbol, parameters, seen) for kw in node.keywords if kw.arg}
            if target:
                function = self.functions[target]
                names = [arg.arg for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs]
                values = dict(zip(names, args))
                values.update({kw.arg:self.helper_parts(kw.value, symbol, parameters, seen) for kw in node.keywords if kw.arg in names})
                return bind_parts(self.helper_parts(self.returns[target][0], target, names, seen), values)
            if imported:
                return [{"call":node.func.id, "arguments":args, "keywords":keywords}]
        return [self.helper_hole(node)]

    def helper_hole(self, node):
        try:
            label = ast.unparse(node)
        except (ValueError, OverflowError, RecursionError):
            self.bounded = True
            label = "source_expression_bound"
        return {"hole":redact(label)[:80]}

    def exported_helpers(self):
        exports = {}
        for (owner, name), values in self.definitions.items():
            if owner != "<module>" or len(values) != 1 or len(exports) >= 128:
                continue
            node = values[0]
            if isinstance(node, ast.Constant) and isinstance(node.value, str) or isinstance(node, (ast.JoinedStr, ast.Name, ast.BinOp)):
                definition = self.definition(node, owner)
                exports[name] = {"parts":self.helper_parts(node, owner), "source":self.ref(definition, self.symbols.get(id(definition), owner))}
        for name, function in self.functions.items():
            if "." in name or len(exports) >= 256 or self.local_function(name, "<module>") != name:
                continue
            returns = self.returns.get(name, [])
            if len(returns) != 1 or not (isinstance(returns[0], ast.Constant) and isinstance(returns[0].value, str) or isinstance(returns[0], (ast.JoinedStr, ast.BinOp))):
                continue
            names = [arg.arg for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs]
            exports[name] = {"parameters":names, "parts":self.helper_parts(returns[0], name, names), "source":self.ref(returns[0], name), "conditions":self.node_conditions.get(id(returns[0]), [])}
        return exports

    def discover(self, node, symbol, role, conditions=(), depth=0, use=None):
        key = (id(node), role)
        if key in self.source_active:
            return
        self.source_active.add(key)
        try:
            self._discover(node, symbol, role, conditions, depth, use)
        finally:
            self.source_active.remove(key)

    def _discover(self, node, symbol, role, conditions=(), depth=0, use=None):
        """Retain fragments only downstream of a semantic message/helper source."""
        use = use or self.ref(node, symbol)
        key = (id(node), role, tuple(conditions), use["line"], use["symbol"])
        if key in self.source_seen:
            return
        self.source_seen.add(key)
        self.source_budget -= 1
        scope = self.node_scopes.get(id(node), symbol)
        if isinstance(node, ast.Name) and (self.scoped_runtime_name(node) or self.source_definitions(node.id, scope) is None):
            return
        if depth > 12 or self.source_budget < 0:
            self.bounded = True
            return
        branch = list(dict.fromkeys([*conditions, *self.node_conditions.get(id(node), [])]))

        def visit(child, owner=scope):
            self.discover(child, owner, role, branch, depth + 1, use)

        if isinstance(node, ast.Name):
            if self.scoped_runtime_name(node):
                return
            definitions = self.source_definitions(node.id, scope)
            if definitions is None:
                return
            for definition in definitions:
                # A lexical alias is the same expression, not another transform.
                self.discover(definition, self.symbols[id(definition)], role, branch, depth, use)
            for mutation in self.mutations.get((scope, node.id), []):
                visit(mutation)
            target = self.local_function(node.id, scope)
            if not definitions and target:
                for returned in self.returns.get(target, []):
                    visit(returned, target)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            target = (
                self.local_function(node.func.id, scope)
                if not self.scoped_runtime_name(node.func)
                else None
            )
            if target:
                self.semantic_functions.add(target)
                for returned in self.returns.get(target, []):
                    visit(returned, target)
            # Arguments of tool-result transforms can carry appended guidance.
            if target or role == "tool":
                for arg in node.args:
                    visit(arg)
            return
        text, literal_chars = self.scaffold(node, scope)
        if literal_chars >= 24:
            identity = self.add(
                node,
                text,
                scope,
                branch,
                "source_fragment",
                role,
                operation="source fragment; runtime inclusion and position unconfirmed",
                source_only=literal_chars,
            )
            if identity in self.components:
                reference = dict(
                    source=use,
                    conditions=branch,
                    operation="source fragment referenced by message/helper construction; payload membership unconfirmed",
                )
                if reference not in self.components[identity]["uses"]:
                    self.components[identity]["uses"].append(reference)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            for child in (node.left, node.right):
                if not isinstance(child, ast.Constant):
                    visit(child)
        elif isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name):
                    visit(part.value)
        elif isinstance(node, ast.IfExp):
            visit(node.body)
            visit(node.orelse)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"strip", "lstrip", "rstrip", "format"}:
                # The wrapper and receiver are one source construction. Follow
                # referenced fragments without emitting the same scaffold twice.
                for index, child in enumerate(ast.walk(node.func.value)):
                    if index >= 4096:
                        self.bounded = True
                        break
                    if isinstance(child, ast.Name):
                        visit(child)
            elif node.func.attr == "join" and node.args:
                visit(node.args[0])
            elif role == "tool":
                for arg in node.args:
                    visit(arg)

    def add(
        self,
        node,
        value,
        symbol,
        conditions,
        kind,
        role="",
        composition="",
        operation="",
        depth=0,
        source_only=None,
    ):
        if depth > 16:
            self.bounded = True
            return ""
        if isinstance(node, ast.Name) and (
            self.scoped_runtime_name(node) or self.source_definitions(node.id, symbol) is None
        ):
            # Outer values can survive unsupported iteration in frontend values.
            # Keep the catalog binding unknown without changing request analysis.
            value = _source_hole(node)
        if not self.within_bound(value):
            return ""
        base = raw(value)
        if isinstance(base, dict) and base.get(TAG) == "choice":
            for alternative in base.get("alternatives", [])[:64]:
                self.add(
                    node,
                    alternative["value"],
                    symbol,
                    [*conditions, alternative.get("condition", "unknown branch")],
                    kind,
                    role,
                    composition,
                    operation,
                    depth + 1,
                )
            return ""
        symbolic = value
        value, unicode_issue = normalize_unicode(redact(materialize(value)))
        if not isinstance(value, str) or not value:
            return ""
        definition = self.definition(node, symbol, text=value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            target = self.local_function(node.func.id, symbol)
            if target and len(self.returns.get(target, [])) == 1:
                definition = self.returns[target][0]
        if isinstance(node, ast.Name) and (
            self.source_definitions(node.id, symbol) is None or self.scoped_runtime_name(node)
        ):
            definition = node
        if source_only is None and kind in {
            "instruction",
            "message",
            "instruction_template",
            "prompt_template",
            "context_template",
        }:
            scaffold, literal_chars = self.scaffold(node, symbol)
            if is_dynamic(value) and literal_chars > len(TOKEN.sub("", value)):
                value, escaped = normalize_unicode(redact(scaffold))
                unicode_issue |= escaped
                source_only = literal_chars
            if kind in {"instruction", "message"}:
                self.discover(node, symbol, role, conditions)
        truncated = len(value) > MAX_TEXT
        if truncated:
            self.bounded = True
            value = value[:MAX_TEXT]
        if source_only is not None:
            source_only = min(source_only, len(TOKEN.sub("", value)))
        ref = self.ref(definition, self.symbols.get(id(definition), self.node_scopes.get(id(definition), symbol)))
        if id(definition) in self.assets:
            ref = {"file": self.assets[id(definition)], "line": 1}
        elif isinstance(symbolic, dict) and symbolic.get(TAG) == "source":
            origin = symbolic.get("source", {})
            if origin.get("file") and origin["file"] != self.file:
                ref = origin
        identity = stable_id(
            ref["file"],
            ref["line"],
            definition.col_offset,
            kind,
            role,
            value,
            composition,
            prefix="prompt",
        )
        use = dict(
            source=self.ref(node, symbol),
            conditions=list(conditions),
            operation=operation or self.operation(node),
            order=self.order_for(node),
        )
        if unicode_issue:
            use["operation"] += "; Unicode escaped; source review required"
        if truncated:
            use["operation"] += f"; retained text truncated at {MAX_TEXT} characters"
        if identity in self.components:
            if use not in self.components[identity]["uses"]:
                self.components[identity]["uses"].append(use)
        elif len(self.components) < MAX_COMPONENTS:
            shadowed = set()
            owner = symbol
            while owner and owner != "<module>":
                shadowed.update(self.shadowed.get(owner, set()))
                owner = owner.rpartition(".")[0]
            references = set()
            if is_dynamic(symbolic):
                for index, child in enumerate(ast.walk(definition)):
                    if index >= 4096:
                        self.bounded = True
                        break
                    if isinstance(child, ast.Name):
                        target = self.definition(child, symbol)
                        if isinstance(target, ast.Name):
                            references.add(target.id)
            self.components[identity] = dict(
                id=identity,
                kind=kind,
                role=role,
                template=value,
                source=ref,
                is_static=not is_dynamic(value),
                variables=sorted(set(TOKEN.findall(value))),
                char_count=len(value),
                literal_char_count=source_only,
                extraction="source_scaffold" if source_only is not None else "value",
                composition=composition,
                uses=[use],
                _symbolic=symbolic if is_dynamic(symbolic) else None,
                _shadowed=sorted(shadowed),
                _references=sorted(references),
            )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and kind in {"instruction", "message", "source_fragment"}:
                self.components[identity]["_parts"] = self.helper_parts(node, symbol)
        else:
            self.bounded = True
        return identity

    def operation(self, node):
        for _ in range(8):
            node = self.parents.get(id(node))
            if node is None:
                break
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                name = node.func.attr
                if name in {"append", "extend", "insert"}:
                    index = ast.unparse(node.args[0])[:80] if name == "insert" and node.args else ""
                    return f"{name} {index}".strip() + "; runtime inclusion unconfirmed"
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                return "concatenation; source order retained, runtime inclusion unconfirmed"
            if isinstance(node, ast.Return):
                return "helper return; runtime inclusion unconfirmed"
        return "message/config construction; runtime inclusion unconfirmed"

    def mapping(self, node, values, symbol, conditions):
        nodes = {
            key.value: value
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        role = values.get("role")
        if isinstance(role, str) and role in {"system", "developer", "user", "assistant", "tool"}:
            if "content" in nodes:
                self.add(
                    nodes["content"],
                    values.get("content"),
                    symbol,
                    conditions,
                    "instruction" if role in {"system", "developer"} else "message",
                    role,
                )
        for key in ("system_message",):
            if key in nodes:
                configuration = []
                parent = self.parents.get(id(node))
                if key == "system_message" and isinstance(parent, ast.Dict):
                    for branch, child in zip(parent.keys, parent.values):
                        if child is node and branch is not None:
                            configuration.append(
                                f"configuration branch {ast.unparse(branch)}; selection unconfirmed"
                            )
                self.add(
                    nodes[key],
                    values.get(key),
                    symbol,
                    [*conditions, *configuration],
                    "instruction",
                    "system",
                )
        function = values.get("function") if values.get("type") == "function" else None
        function_node = nodes.get("function")
        if values.get("type") == "function" and "name" in values and "parameters" in values:
            function, function_node = values, node
        if not isinstance(function, dict) or not isinstance(function_node, ast.Dict):
            return
        if "name" not in function or "parameters" not in function:
            return
        text = self.schema_text(values)
        if text is None:
            return
        group = stable_id(self.file, node.lineno, symbol, prefix="composition")
        self.add(
            node,
            text,
            symbol,
            conditions,
            "tool_schema",
            composition=group,
            operation="serialized schema template; includes child descriptions; usage unconfirmed",
        )

        def descriptions(current, data, path=""):
            if isinstance(current, (ast.List, ast.Tuple)) and isinstance(data, list):
                for index, (child, item) in enumerate(zip(current.elts, data)):
                    descriptions(child, item, path + f"[{index}]")
                return
            if not isinstance(current, ast.Dict) or not isinstance(data, dict):
                return
            for key, child in zip(current.keys, current.values):
                if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                    continue
                name = key.value
                if name == "description":
                    self.add(
                        child,
                        data.get(name),
                        symbol,
                        conditions,
                        "tool_description" if not path else "parameter_description",
                        composition=group,
                    )
                elif name in data:
                    descriptions(child, data[name], path + "." + name)

        descriptions(function_node, function)

    def schema_text(self, value):
        if not self.within_bound(value):
            return None
        try:
            return json.dumps(redact(materialize(value)), ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError, OverflowError, RecursionError):
            # Optional inventory must not discard independent provider discovery.
            self.bounded = True
            return None

    def named(self, node, value, name, symbol, conditions, returned=False):
        if INSTRUCTION_NAME.search(name) or name in self.semantic_helpers:
            if not self.within_bound(value):
                return
            text = materialize(value)
            _, literal_chars = self.scaffold(node, symbol)
            if isinstance(text, str) and max(len(TOKEN.sub("", text).strip()), literal_chars) >= 40:
                kind = (
                    "instruction_template"
                    if re.search(r"system|instruction|guidance", name, re.I)
                    or name in self.semantic_helpers
                    else "prompt_template"
                )
                if "runtime_context" in name.lower():
                    kind = "context_template"
                self.add(
                    node,
                    value,
                    symbol,
                    conditions,
                    kind,
                    operation="instruction helper return; runtime inclusion unconfirmed"
                    if returned
                    else "named instruction template; usage unconfirmed",
                )
                if returned:
                    self.discover(node, symbol, "", conditions)

    def finish(self):
        for records in self.order_events.values():
            if len(self.components) >= MAX_COMPONENTS:
                self.bounded = True
                break
            source = records[0]["source"]
            identity = stable_id(source, records, prefix="prompt_order")
            self.components[identity] = dict(id=identity, kind="source_order", template="", source=source, char_count=0, uses=[dict(source=source, operation="source assembly; runtime inclusion unconfirmed", order=records)])
        # Serialized content blocks and tool-result callbacks are semantic sources,
        # even when their returned containers cannot be reconstructed.
        seen = set()
        for node in self.parents.values():
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if (
                        isinstance(key, ast.Constant)
                        and key.value in {"contentBlock", "skillBlocks"}
                        and isinstance(self.parents.get(id(node)), ast.Return)
                        and not isinstance(value, ast.Constant)
                    ):
                        self.discover(value, self.node_scopes.get(id(node), "<module>"), "")
            elif isinstance(node, ast.Call):
                keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                if {"model", "messages"} <= keywords.keys() and any(
                    key.startswith("build_") and "tool" in key for key in keywords
                ):
                    for key, value in keywords.items():
                        if key.startswith(("perform_", "execute_")):
                            self.discover(value, self.node_scopes.get(id(node), "<module>"), "tool")

    def call(self, node, args, symbol, conditions):
        name = ast.unparse(node.func).lower()
        # Injection helpers are a semantic use even if the history is unknown.
        if "inject" in name and ("system" in name or "instruction" in name) and len(args) > 1:
            identity = self.add(
                node.args[1],
                args[1],
                symbol,
                conditions,
                "instruction",
                "system",
                operation="injection helper argument; insertion order requires source review",
            )
            if isinstance(node.func, ast.Name) and identity in self.components:
                target = self.local_function(node.func.id, symbol)
                orders = [record for records in self.order_events.values() for record in records if record["source"]["symbol"] == target]
                if orders:
                    self.components[identity]["uses"][-1]["order"] = orders

    def request(self, node, request, symbol, conditions):
        nodes = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        for field in ("system", "instructions", "prompt", "input"):
            if field in request:
                instruction = field in {"system", "instructions"}
                self.add(
                    nodes.get(field, node),
                    request[field],
                    symbol,
                    conditions,
                    "instruction" if instruction else "message",
                    "system" if instruction else "user",
                )
        # Literal schemas were captured at their definitions. Asset-backed schemas
        # have no Python dict node, so retain their source and JSON field paths here.
        tools = request.get("tools")
        if not isinstance(tools, dict) or tools.get(TAG) != "source":
            return
        origin = tools.get("source", {})
        values = raw(tools)
        if not isinstance(values, list) or not self.within_bound(values):
            return
        for index, tool in enumerate(values[:512]):
            if not isinstance(tool, dict) or tool.get("type") != "function":
                continue
            function = tool.get("function", tool)
            if not isinstance(function, dict) or not {"name", "parameters"} <= function.keys():
                continue
            group = stable_id(origin, index, prefix="composition")
            text = self.schema_text(tool)
            if text is None:
                continue
            self.add(
                node,
                sourced(text, {**origin, "symbol": f"tools[{index}]"}),
                symbol,
                conditions,
                "tool_schema",
                composition=group,
                operation="serialized asset schema template; includes child descriptions; usage unconfirmed",
            )

            def descriptions(value, path="", depth=0):
                if depth > 32:
                    self.bounded = True
                    return
                if isinstance(value, list):
                    for number, child in enumerate(value):
                        descriptions(child, path + f"[{number}]", depth + 1)
                elif isinstance(value, dict):
                    for key, child in value.items():
                        if key == "description":
                            self.add(
                                node,
                                sourced(
                                    child, {**origin, "symbol": f"tools[{index}]{path}.description"}
                                ),
                                symbol,
                                conditions,
                                "tool_description" if not path else "parameter_description",
                                composition=group,
                            )
                        else:
                            descriptions(child, path + "." + key, depth + 1)

            descriptions(function)


def build_components(parsed, routes):
    """Associate only explicit construction-function paths, never whole modules."""
    from airoute.scanner import _module, source_scope

    modules = {_module(file): file for file in parsed}

    def component_target(file, module):
        if file.endswith(".py") and module.startswith(".") and "/" not in module:
            dots = len(module) - len(module.lstrip("."))
            parts = list(Path(file).parent.parts)
            if dots > len(parts) + 1:
                return None
            return modules.get(".".join(parts[:len(parts) - dots + 1] + module.lstrip(".").split(".")))
        if not file.endswith(".py") and not module.startswith("."):
            return None
        if module.startswith("."):
            parts = list(Path(file).parent.parts)
            for part in module.split("/"):
                if part == "..":
                    if not parts:
                        return None
                    parts.pop()
                elif part not in {".", ""}:
                    parts.append(part)
            stem = "/".join(parts)
            for candidate in [stem, *(stem + ext for ext in (".js", ".ts", ".tsx", "/index.js", "/index.ts"))]:
                if candidate in parsed:
                    return candidate
            return None
        return modules.get(module)

    def exported(file, name, seen=()):
        if len(seen) >= 8 or (file, name) in seen:
            return None
        entry = parsed[file].get("component_exports", {}).get(name)
        if entry and "local" in entry:
            return exported(file, entry["local"], (*seen, (file, name)))
        if entry and "reexport" in entry:
            module, alias = entry["reexport"]
            target = component_target(file, module)
            return exported(target, alias, (*seen, (file, name))) if target else None
        return (file, entry) if entry else None

    def resolved_parts(file, parts, seen=(), conditions=None):
        conditions = [] if conditions is None else conditions
        result, origin = [], None
        for part in parts[:4096]:
            if not isinstance(part, dict) or not ("binding" in part or "call" in part):
                result.append(part)
                continue
            name = part.get("binding", part.get("call"))
            imported_name = parsed[file].get("component_imports", {}).get(name)
            found = None
            if imported_name and len(seen) < 8 and (file, name) not in seen:
                module, alias = imported_name
                target = component_target(file, module)
                found = exported(target, alias) if target else None
            if found:
                target, entry = found
                conditions.extend(f"helper source condition in {target}: {c}" for c in entry.get("conditions", []) if c not in conditions)
                body = entry.get("parts", [])
                if "call" in part and "parameters" in entry:
                    arguments = {p: resolved_parts(file, a, (*seen, (file, name)))[0] for p, a in zip(entry["parameters"], part.get("arguments", []))}
                    arguments.update({p:resolved_parts(file, a, (*seen, (file, name)))[0] for p, a in part.get("keywords", {}).items() if p in entry["parameters"]})
                    body = bind_parts(body, arguments)
                elif "parameters" in entry:
                    result.append({"hole": name})
                    continue
                body, _ = resolved_parts(target, body, (*seen, (file, name)), conditions)
                result.extend(body)
                if len(parts) == 1:
                    origin = entry.get("source")
            else:
                result.append({"hole": name})
            if len(result) > 4096:
                parsed[file]["prompt_component_bound"] = True
                return [{"hole":"import_parts_bound"}], None
        return result, origin

    def imported(file, alias, seen=()):
        if len(seen) >= 8 or (file, alias) in seen:
            return None
        name = parsed[file].get("imports", {}).get(alias, "")
        if name.startswith("."):
            dots = len(name) - len(name.lstrip("."))
            parts = list(Path(file).parent.parts)
            if dots > len(parts) + 1:
                return None
            name = ".".join(parts[: len(parts) - dots + 1] + [name.lstrip(".")])
        module, _, binding = name.rpartition(".")
        target = modules.get(module) if name else file
        binding = binding if name else alias
        if target is None:
            return None
        value = parsed[target].get("globals", {}).get(binding)
        if value is None:
            return None
        if not _value_fits(value):
            parsed[file]["prompt_component_bound"] = True
            return None
        other = parsed[target].get("global_name_initializers", {}).get(binding)
        if other and isinstance(value, str) and TOKEN.fullmatch(value):
            resolved = imported(target, other, (*seen, (file, alias)))
            if resolved is not None:
                return resolved
        return value, {
            "file": target,
            "line": parsed[target].get("global_lines", {}).get(binding, 1),
            "symbol": binding,
        }

    owners: dict[str, list[str]] = {}
    for route in routes:
        nodes = {edge.source for edge in route.edges} | {edge.target for edge in route.edges}
        nodes.add(f"{route.entrypoint.file}:{route.entrypoint.symbol}")
        for key in nodes:
            owners.setdefault(key, []).append(route.id)
    components = []
    for file, data in parsed.items():
        for value in data.get("prompt_components", []):
            value = dict(value)
            parts = value.pop("_parts", None)
            if parts is not None:
                helper_conditions = []
                parts, origin = resolved_parts(file, parts, conditions=helper_conditions)
                for use in value["uses"]:
                    use["conditions"] = list(dict.fromkeys([*use.get("conditions", []), *helper_conditions]))
                text, literals, bounded = render_parts(parts)
                if bounded:
                    data["prompt_component_bound"] = True
                retained = value.get("literal_char_count")
                retained = retained if retained is not None else len(TOKEN.sub("", value["template"]))
                if literals >= retained:
                    value.update(template=text, literal_char_count=literals, char_count=len(text), is_static=not is_dynamic(text), variables=sorted(set(TOKEN.findall(text))))
                    if origin:
                        value["source"] = origin
                    value["id"] = stable_id(value["id"], value["source"], text, prefix="prompt")
            symbolic = value.pop("_symbolic", None)
            shadowed = value.pop("_shadowed", [])
            references = value.pop("_references", [])
            if symbolic is not None:
                tokens = TOKEN.findall(json.dumps(symbolic, ensure_ascii=False))
                bindings = {}
                refs = []
                for alias in dict.fromkeys(
                    token[6:].split(".")[0] for token in tokens if token.startswith("input.")
                ):
                    if alias in shadowed or alias not in references:
                        continue
                    result = imported(file, alias)
                    if result is not None:
                        bindings[alias] = result[0]
                        refs.append(result[1])
                if bindings:
                    text = redact(materialize(substitute(symbolic, bindings)))
                    if isinstance(text, str) and len(TOKEN.sub("", text)) >= len(
                        TOKEN.sub("", value["template"])
                    ):
                        reference_only = bool(TOKEN.fullmatch(value["template"]))
                        value.update(
                            template=text,
                            char_count=len(text),
                            is_static=not is_dynamic(text),
                            variables=sorted(set(TOKEN.findall(text))),
                            extraction="value",
                            literal_char_count=None,
                        )
                        if len(refs) == 1 and reference_only:
                            value["source"] = refs[0]
                        value["id"] = stable_id(value["id"], text, prefix="prompt")
            component = PromptComponent.model_validate(value)
            component.scope = source_scope(file)
            for use in component.uses:
                if not use.operation.startswith(
                    ("named instruction template", "source fragment; runtime inclusion")
                ):
                    use.route_ids = sorted(set(owners.get(f"{file}:{use.source.symbol}", [])))
            components.append(component)
    return sorted(components, key=component_rank)


def component_rank(component):
    prose = component.kind not in {"tool_schema", "parameter_description"}
    retained = len(TOKEN.sub("", component.template).strip())
    return (
        not bool(retained),
        not component.is_static,
        not prose,
        -retained,
        component.source.file,
        component.source.line,
        component.id,
    )


def component_text(components, route_id=None):
    from airoute._prompt_order import order_text
    selected = [
        c for c in components if route_id is None or any(route_id in u.route_ids for u in c.uses)
    ]
    lines = [
        f"SOURCE COMPONENTS · {len(selected)} records",
        "Retained chars. Records overlap; do not sum.",
        "Paths do not prove payload membership.",
        "",
    ]
    for c in selected:
        lines += [
            f"{c.char_count:>7} chars · {c.kind} · {c.role}".rstrip(" ·"),
            f"        {c.source.file}:{c.source.line}",
        ]
    lines += ["", "FULL SOURCE TEXT", ""]
    for c in selected:
        routes = {rid for use in c.uses for rid in use.route_ids}
        lines += [
            f"[{c.kind.upper()} / {c.role or 'tool/template'}] {c.char_count} chars · "
            f"{'static' if c.is_static else 'placeholders'} · {len(routes)} construction paths",
            f"{c.source.file}:{c.source.line} · {c.source.symbol}",
            f"Composition: {c.composition or 'independent source; may overlap other templates'}",
        ]
        if c.extraction == "source_scaffold":
            lines.append(
                f"Source scaffold · {c.literal_char_count} known literal chars; runtime holes are not source text or payload sizes."
            )
        for use in c.uses:
            lines.append(
                f"  {use.source.file}:{use.source.line}: {use.operation}; "
                f"conditions: {' and '.join(use.conditions) or 'not established'}; "
                f"routes: {', '.join(use.route_ids) or 'usage unconfirmed'}"
            )
            if use.order:
                lines.append("    Order: " + order_text(use.order))
        lines += [c.template, ""]
    return "\n".join(lines)
