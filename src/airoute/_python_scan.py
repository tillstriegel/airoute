"""Python AST frontend. All values are symbolic; application code never runs."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from airoute._source import is_dynamic, placeholder, redact, sink_kind, stable_id
from airoute._values import TAG, operation, reduce_value, request_mapping, sourced
from airoute._prompt_components import PromptCollector

MAX_LITERAL = 200_000


def parse_python(path: Path, root: Path, source: str) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    tree = ast.parse(source, filename=relative)
    prompts = PromptCollector(relative, tree)
    imports: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                imports[alias.asname or alias.name.split(".")[0]] = alias.name
        if isinstance(statement, ast.ImportFrom):
            module = "." * statement.level + (statement.module or "")
            for alias in statement.names:
                imports[alias.asname or alias.name] = module + "." + alias.name
    dependencies: dict[str, str] = {}
    prompts.imports = imports
    functions: list[dict[str, Any]] = []
    paths: dict[str, Path] = {}
    module_global_names: set[str] = set()
    lexical: dict[str, ast.AST] = {}

    def index_nodes(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbol = prefix + node.name
                if not isinstance(node, ast.ClassDef):
                    lexical[symbol] = node
                index_nodes(node.body, symbol + ".")

    index_nodes(tree.body)

    def return_dependencies(node, params):
        names = {name: {name} for name in params}
        returned = set()

        def used(expr, env):
            if isinstance(expr, ast.Name):
                return env.get(expr.id, set())
            return (
                set().union(*(used(child, env) for child in ast.iter_child_nodes(expr)))
                if expr is not None
                else set()
            )

        def walk(body, env, controls):
            for statement in body:
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                    value = used(statement.value, env) | controls
                    for target in (
                        statement.targets
                        if isinstance(statement, ast.Assign)
                        else [statement.target]
                    ):
                        if isinstance(target, ast.Name):
                            env[target.id] = value
                elif isinstance(statement, ast.Return):
                    returned.update(used(statement.value, env) | controls)
                elif isinstance(statement, ast.If):
                    control = controls | used(statement.test, env)
                    left, right = dict(env), dict(env)
                    walk(statement.body, left, control)
                    walk(statement.orelse, right, control)
                    env.update(
                        {
                            key: left.get(key, set()) | right.get(key, set())
                            for key in left.keys() | right.keys()
                        }
                    )
                elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                    control = controls | used(
                        statement.iter
                        if isinstance(statement, (ast.For, ast.AsyncFor))
                        else statement.test,
                        env,
                    )
                    if isinstance(statement, (ast.For, ast.AsyncFor)) and isinstance(
                        statement.target, ast.Name
                    ):
                        env[statement.target.id] = control
                    walk(statement.body, env, control)
                    walk(statement.orelse, env, controls)
                elif isinstance(statement, (ast.Try, ast.TryStar)):
                    walk(statement.body, env, controls)
                    for handler in statement.handlers:
                        walk(handler.body, env, controls)
                    walk(statement.orelse, env, controls)
                    walk(statement.finalbody, env, controls)
                elif isinstance(statement, (ast.With, ast.AsyncWith)):
                    walk(statement.body, env, controls)

        walk(node.body, names, set())
        return sorted(returned)

    class Body:
        def __init__(self, symbol: str, globals_: dict[str, Any], params: list[str] | None = None):
            self.symbol = symbol
            self.env = dict(globals_)
            self.env.update({name: placeholder(name) for name in (params or [])})
            self.calls: list[dict[str, Any]] = []
            self.conditions: list[str] = []
            self.loop_depth = 0
            self.returns: list[Any] = []
            self.return_conditions: list[str] = []
            self.notes: list[str] = []
            self.paths = dict(paths)

        def ref(self, node: ast.AST) -> dict[str, Any]:
            return {"file": relative, "line": node.lineno, "symbol": self.symbol}

        @staticmethod
        def rejects(body):
            return bool(body) and (
                isinstance(body[-1], (ast.Raise, ast.Return))
                or isinstance(body[-1], ast.If)
                and Body.rejects(body[-1].body)
                and Body.rejects(body[-1].orelse)
            )

        def choice(self, left: Any, right: Any, condition: str) -> Any:
            if left == right:
                return left
            if (
                isinstance(left, dict)
                and isinstance(right, dict)
                and TAG not in left
                and TAG not in right
            ):
                return {
                    key: self.choice(left.get(key), right.get(key), condition)
                    for key in sorted(left.keys() | right.keys())
                }
            return operation(
                "choice",
                alternatives=[
                    {"value": left, "condition": condition},
                    {"value": right, "condition": "not (" + condition + ")"},
                ],
            )

        def text(self, node: ast.AST) -> str:
            try:
                return ast.unparse(node)[:1500]
            except Exception:
                return "unknown_expression"

        def literal_path(self, node: ast.AST) -> Path | None:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return Path(node.value)
            if isinstance(node, ast.Name) and node.id == "__file__":
                return path
            if isinstance(node, ast.Name):
                return self.paths.get(node.id)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "resolve"
            ):
                return self.literal_path(node.func.value)
            if (
                isinstance(node, ast.Call)
                and self.text(node.func) in {"Path", "pathlib.Path"}
                and node.args
            ):
                return self.literal_path(node.args[0])
            if isinstance(node, ast.Attribute) and node.attr == "parent":
                parent = self.literal_path(node.value)
                return parent.parent if parent else None
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                left, right = self.literal_path(node.left), self.literal_path(node.right)
                return left / right if left is not None and right is not None else None
            return None

        def read_asset(self, node: ast.Call) -> Any:
            if not isinstance(node.func, ast.Attribute):
                return None
            candidate: Path | None = None
            if node.func.attr == "read_text":
                candidate = self.literal_path(node.func.value)
            elif (
                self.text(node.func) == "json.load"
                and node.args
                and isinstance(node.args[0], ast.Name)
            ):
                candidate = self.paths.get(node.args[0].id)
            elif (
                node.func.attr == "read"
                and isinstance(node.func.value, ast.Call)
                and self.text(node.func.value.func) == "open"
                and node.func.value.args
            ):
                candidate = self.literal_path(node.func.value.args[0])
            if candidate is None:
                return None
            candidate = path.parent / candidate if not candidate.is_absolute() else candidate
            try:
                if candidate.is_symlink() or any(
                    p.is_symlink() for p in candidate.parents if p != root.parent
                ):
                    return None
                candidate = candidate.resolve()
                candidate.relative_to(root)
                if (
                    candidate.suffix.lower()
                    not in {".txt", ".md", ".prompt", ".jinja", ".jinja2", ".j2", ".json"}
                    or candidate.stat().st_size > MAX_LITERAL
                ):
                    return None
                data = candidate.read_bytes()
                dependencies[candidate.relative_to(root).as_posix()] = hashlib.sha256(
                    data
                ).hexdigest()
                prompts.assets[id(node)] = candidate.relative_to(root).as_posix()
                text = data.decode("utf-8")
                value = redact(json.loads(text) if self.text(node.func) == "json.load" else text)
                return (
                    sourced(value, {"file": candidate.relative_to(root).as_posix(), "line": 1})
                    if self.text(node.func) == "json.load"
                    else value
                )
            except (OSError, UnicodeError, ValueError):
                return None

        def expr(self, node: ast.AST | None) -> Any:
            if node is None:
                return None
            if isinstance(node, ast.Constant):
                if isinstance(node.value, (str, bool, int, float)) or node.value is None:
                    return redact(
                        node.value[:MAX_LITERAL] if isinstance(node.value, str) else node.value
                    )
                return placeholder("literal")
            if isinstance(node, ast.Name):
                owner = self.symbol
                while node.id not in self.env:
                    candidate = owner + "." + node.id if owner else node.id
                    if candidate in lexical:
                        loads = {
                            n.id
                            for n in ast.walk(lexical[candidate])
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                        }
                        return operation(
                            "function",
                            target=relative + ":" + candidate,
                            captures={
                                name: self.env[name]
                                for name in loads
                                if name in self.env and name not in module_global_names
                            },
                        )
                    if not owner:
                        break
                    owner = owner.rsplit(".", 1)[0] if "." in owner else ""
                value = self.env.get(node.id, placeholder(node.id))
                if isinstance(value, str) and value.startswith(
                    ("{{input.branch_", "{{input.loop_")
                ):
                    self.notes.append(
                        f"Context assembled through a branch or loop needs an explicit fixture at {relative}:{node.lineno}: {node.id}"
                    )
                return value
            if isinstance(node, ast.Await):
                return self.expr(node.value)
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                return self.expr(node.value)
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                result: list[Any] = []
                for element in node.elts:
                    if isinstance(element, ast.Starred):
                        item = self.expr(element.value)
                        if isinstance(item, list):
                            result.extend(item)
                        else:
                            self.notes.append(
                                f"Dynamic list expansion at {relative}:{node.lineno}: {self.text(element)}"
                            )
                            result.append(item)
                    else:
                        result.append(self.expr(element))
                return result
            if isinstance(node, ast.Dict):
                values: dict[str, Any] = {}
                for key, value in zip(node.keys, node.values):
                    if key is None:
                        expanded = self.expr(value)
                        if isinstance(expanded, dict) and TAG not in expanded:
                            values.update(expanded)
                        else:
                            values["__dynamic_unpack__"] = expanded
                    else:
                        key_value = self.expr(key)
                        values[str(key_value)] = self.expr(value)
                prompts.mapping(node, values, self.symbol, self.conditions)
                return redact(values)
            if isinstance(node, ast.JoinedStr):
                pieces = []
                for part in node.values:
                    if isinstance(part, ast.FormattedValue):
                        pieces.append(
                            {
                                "value": self.expr(part.value),
                                "conversion": chr(part.conversion) if part.conversion != -1 else "",
                                "spec": self.expr(part.format_spec) if part.format_spec else "",
                            }
                        )
                    else:
                        pieces.append(self.expr(part))
                return reduce_value(operation("interpolate", parts=pieces, source=self.ref(node)))
            if isinstance(node, ast.BinOp):
                left, right = self.expr(node.left), self.expr(node.right)
                if isinstance(node.op, ast.BitOr):
                    return reduce_value(operation("merge", left=left, right=right))
                if (
                    isinstance(node.op, ast.Add)
                    and type(left) is type(right)
                    and isinstance(left, (str, list, int, float))
                ):
                    combined = left + right
                    return combined[:MAX_LITERAL] if isinstance(combined, (str, list)) else combined
                if (
                    isinstance(node.op, ast.Mult)
                    and isinstance(left, str)
                    and isinstance(right, int)
                    and 0 <= right <= 20000
                    and len(left) * right <= MAX_LITERAL
                ):
                    return left * right
                return placeholder("expr_" + str(node.lineno))
            if isinstance(node, ast.UnaryOp):
                value = self.expr(node.operand)
                if isinstance(node.op, ast.USub) and isinstance(value, (int, float)):
                    return -value
                return placeholder("expr_" + str(node.lineno))
            if isinstance(node, ast.Attribute):
                if self.text(node) in self.env:
                    return self.env[self.text(node)]
                if self.text(node) in {"request.json", "request.args", "request.form"}:
                    return operation("request", source=self.ref(node))
                callback_sink = sink_kind(self.text(node), {})
                if callback_sink:
                    return operation(
                        "callable",
                        callee=self.text(node),
                        sink=list(callback_sink),
                        source=self.ref(node),
                    )
                value = self.expr(node.value)
                if isinstance(value, dict) and node.attr in value:
                    return value[node.attr]
                if isinstance(value, str) and value.startswith("{{steps."):
                    if node.attr in {
                        "choices",
                        "message",
                        "content",
                        "output_text",
                        "text",
                        "output",
                        "data",
                    }:
                        return value
                    self.notes.append(
                        f"Response field .{node.attr} needs explicit extraction at {relative}:{node.lineno}"
                    )
                    return value
                if isinstance(value, str) and value.startswith("{{input.") and value.endswith("}}"):
                    return value[:-2] + "." + node.attr + "}}"
                return placeholder(self.text(node))
            if isinstance(node, ast.Subscript):
                value = self.expr(node.value)
                if (
                    isinstance(value, str)
                    and value.startswith("{{steps.")
                    and isinstance(node.slice, ast.Constant)
                    and node.slice.value == 0
                ):
                    return value
                if isinstance(value, str) and value.startswith("{{steps."):
                    self.notes.append(
                        f"Response indexing needs explicit extraction at {relative}:{node.lineno}: {self.text(node.slice)}"
                    )
                if isinstance(node.slice, ast.Slice):
                    lower = self.expr(node.slice.lower)
                    upper = self.expr(node.slice.upper)
                    if (
                        isinstance(value, (list, str))
                        and not is_dynamic(value)
                        and (lower is None or isinstance(lower, int))
                        and (upper is None or isinstance(upper, int))
                    ):
                        return value[lower:upper]
                    return placeholder(self.text(node))
                index = self.expr(node.slice)
                if (
                    isinstance(value, str)
                    and value.startswith("{{input.")
                    and value.endswith("}}")
                    and isinstance(index, (str, int))
                    and not is_dynamic(index)
                ):
                    return value[:-2] + "." + str(index) + "}}"
                if isinstance(value, (list, dict)) and not is_dynamic(index):
                    try:
                        return value[index]
                    except (KeyError, IndexError, TypeError):
                        pass
                return reduce_value(
                    operation("get", container=value, key=index, source=self.ref(node))
                )
            if isinstance(node, ast.IfExp):
                self.notes.append(
                    f"Conditional value requires a fixture at {relative}:{node.lineno}: {self.text(node.test)}"
                )
                return self.choice(
                    self.expr(node.body), self.expr(node.orelse), self.text(node.test)
                )
            if isinstance(node, ast.Lambda):
                symbol = self.symbol + ".lambda_" + str(node.lineno) + "_" + str(node.col_offset)
                params = [
                    arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                ]
                loads = {
                    n.id
                    for n in ast.walk(node.body)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                }
                captures = {
                    name: self.env[name]
                    for name in loads
                    if name in self.env and name not in module_global_names and name not in params
                }
                child = Body(
                    symbol, {**self.env, **{name: placeholder(name) for name in captures}}, params
                )
                returned = child.expr(node.body)
                functions.append(
                    {
                        "symbol": symbol,
                        "name": symbol,
                        "label": symbol,
                        "file": relative,
                        "line": node.lineno,
                        "end_line": node.end_lineno,
                        "params": params,
                        "defaults": {},
                        "calls": child.calls,
                        "return": returned,
                        "notes": child.notes,
                        "decorators": [],
                        "deferred": True,
                    }
                )
                return operation(
                    "function",
                    target=relative + ":" + symbol,
                    captures=captures,
                )
            if isinstance(node, ast.BoolOp):
                values = [self.expr(item) for item in node.values]
                result = values[-1]
                for item in reversed(values[:-1]):
                    if not is_dynamic(item) and not (isinstance(item, dict) and TAG in item):
                        result = (
                            (item or result)
                            if isinstance(node.op, ast.Or)
                            else (result if item else item)
                        )
                    else:
                        result = self.choice(item, result, self.text(node.values[0]))
                return result
            if isinstance(node, ast.Call):
                asset = self.read_asset(node)
                if asset is not None:
                    return asset
                callee = self.text(node.func)
                args = [self.expr(a) for a in node.args]
                prompts.call(node, args, self.symbol, self.conditions)
                kwargs: dict[str, Any] = {}
                for keyword in node.keywords:
                    value = self.expr(keyword.value)
                    if keyword.arg is None:
                        if isinstance(value, dict) and TAG not in value:
                            kwargs.update(value)
                        else:
                            kwargs["__dynamic_kwargs__"] = value
                    else:
                        kwargs[keyword.arg] = value
                if callee in {"request.get_json", "request.json"}:
                    return operation("request", source=self.ref(node))
                if imports.get(callee, callee) in {"dataclasses.replace", "copy.replace"} and args:
                    return operation(
                        "replace", value=args[0], changes=kwargs, source=self.ref(node)
                    )
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"strip", "lower", "upper"}
                    and not args
                    and not kwargs
                ):
                    value = self.expr(node.func.value)
                    if isinstance(value, str) and not is_dynamic(value):
                        return {"strip": str.strip, "lower": str.lower, "upper": str.upper}[
                            node.func.attr
                        ](value)
                    return operation(
                        "transform", name=node.func.attr, arguments=[value], source=self.ref(node)
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and args:
                    return reduce_value(
                        operation(
                            "get",
                            container=self.expr(node.func.value),
                            key=args[0],
                            default=args[1] if len(args) > 1 else None,
                            source=self.ref(node),
                        )
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"copy", "update"}:
                    container = self.expr(node.func.value)
                    if isinstance(container, dict) and TAG not in container:
                        result = dict(container)
                        if node.func.attr == "update":
                            if args and isinstance(args[0], dict) and TAG not in args[0]:
                                result.update(args[0])
                            elif args:
                                result["__dynamic_unpack__"] = args[0]
                            result.update(kwargs)
                            self.bind(node.func.value, result)
                            return None
                        return result
                if (
                    callee in {"str", "int", "float", "bool"}
                    and len(args) == 1
                    and not is_dynamic(args[0])
                    and not (isinstance(args[0], dict) and TAG in args[0])
                ):
                    try:
                        return {"str": str, "int": int, "float": float, "bool": bool}[callee](
                            args[0]
                        )
                    except (ValueError, TypeError):
                        pass
                if callee in {"str", "int", "float", "bool"} and args:
                    return operation(
                        "transform", name=callee, arguments=args, source=self.ref(node)
                    )
                if (
                    callee in {"json.dumps", "json.JSONEncoder.encode"}
                    and args
                    and not is_dynamic(args[0])
                ):
                    return json.dumps(args[0], ensure_ascii=False)
                if callee in {"deepcopy", "copy.deepcopy", "copy"} and args:
                    return args[0]
                if callee == "dict":
                    return {**(args[0] if args and isinstance(args[0], dict) else {}), **kwargs}
                if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                    template = self.expr(node.func.value)
                    if isinstance(template, str):
                        import string

                        try:
                            fields = list(string.Formatter().parse(template))
                            if all(
                                (
                                    name is None
                                    or name == ""
                                    or name.isdigit()
                                    or name.isidentifier()
                                )
                                for _, name, spec, conversion in fields
                            ):
                                pieces, automatic = [], 0
                                for literal, name, spec, conversion in fields:
                                    pieces.append(literal)
                                    if name is not None:
                                        if name == "":
                                            item = args[automatic]
                                            automatic += 1
                                        else:
                                            item = (
                                                args[int(name)] if name.isdigit() else kwargs[name]
                                            )
                                        pieces.append(
                                            {
                                                "value": item,
                                                "spec": spec,
                                                "conversion": conversion or "",
                                            }
                                        )
                                return reduce_value(
                                    operation("interpolate", parts=pieces, source=self.ref(node))
                                )
                        except (KeyError, IndexError, ValueError, AttributeError):
                            pass
                        self.notes.append(
                            f"Complex string formatting needs a fixture at {relative}:{node.lineno}"
                        )
                        return operation(
                            "transform",
                            name="format",
                            arguments=[template, args, kwargs],
                            source=self.ref(node),
                        )
                if isinstance(node.func, ast.Attribute) and node.func.attr == "join":
                    separator = self.expr(node.func.value)
                    if (
                        isinstance(separator, str)
                        and args
                        and isinstance(args[0], list)
                        and all(isinstance(x, str) for x in args[0])
                    ):
                        return separator.join(args[0])[:MAX_LITERAL]
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"append", "extend"}
                    and isinstance(node.func.value, ast.Name)
                ):
                    target = node.func.value.id
                    if isinstance(self.env.get(target), list) and args:
                        old = list(self.env[target])
                        self.env[target] = old + (
                            args[0]
                            if node.func.attr == "extend" and isinstance(args[0], list)
                            else [args[0]]
                        )
                        return None
                request = dict(kwargs)
                url = str(args[0]) if args else ""
                http_stream = (
                    callee.lower().endswith(".stream")
                    and len(args) > 1
                    and isinstance(args[0], str)
                    and args[0].upper() == "POST"
                )
                if http_stream:
                    url = str(args[1])
                if callee.lower().endswith(".post") or http_stream:
                    body = kwargs.get("json", kwargs.get("data"))
                    request = request_mapping(body)
                if "generate_content" in callee.lower() and args and "contents" not in request:
                    request["contents"] = args[0]
                kind = sink_kind(callee, request, url)
                if kind:
                    prompts.request(node, request, self.symbol, self.conditions)
                event_id = stable_id(
                    relative, self.symbol, node.lineno, node.col_offset, prefix="event"
                )
                self.calls.append(
                    {
                        "id": event_id,
                        "callee": callee,
                        "receiver": self.expr(node.func.value)
                        if isinstance(node.func, ast.Attribute)
                        else None,
                        "args": args,
                        "kwargs": kwargs,
                        "request": request,
                        "sink": kind,
                        "url": url,
                        "line": node.lineno,
                        "end_line": node.end_lineno,
                        "conditions": list(self.conditions),
                        "loop_depth": self.loop_depth,
                        "context_sources": [
                            self.text(k.value)
                            for k in node.keywords
                            if k.arg
                            in {"messages", "input", "contents", "prompt", "system", "instructions"}
                        ],
                    }
                )
                return "{{steps." + event_id + ".output}}"
            if isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                self.notes.append(
                    f"Comprehension context needs a fixture at {relative}:{node.lineno}"
                )
                previous_depth = self.loop_depth
                self.loop_depth += len(node.generators)
                self.conditions.append("comprehension: " + self.text(node)[:160])
                if isinstance(node, ast.DictComp):
                    self.expr(node.key)
                    self.expr(node.value)
                else:
                    self.expr(node.elt)
                self.conditions.pop()
                self.loop_depth = previous_depth
                return placeholder("comprehension_" + str(node.lineno))
            return placeholder("expr_" + str(getattr(node, "lineno", 0)))

        def bind(self, target: ast.AST, value: Any) -> None:
            if isinstance(target, ast.Name):
                self.env[target.id] = value
            elif isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, list):
                for item, item_value in zip(target.elts, value):
                    self.bind(item, item_value)
            elif isinstance(target, (ast.List, ast.Tuple)):
                for index, item in enumerate(target.elts):
                    self.bind(item, reduce_value(operation("get", container=value, key=str(index))))
            elif isinstance(target, ast.Subscript):
                container, key = self.expr(target.value), self.expr(target.slice)
                if isinstance(container, dict) and TAG not in container and not is_dynamic(key):
                    self.bind(target.value, {**container, str(key): value})
            elif isinstance(target, ast.Attribute):
                self.env[self.text(target)] = value

        def walk(self, statements: list[ast.stmt]) -> None:
            for statement in statements:
                if isinstance(statement, ast.Assign):
                    value = self.expr(statement.value)
                    if isinstance(value, str):
                        prompts.binding_text[id(statement.value)] = value
                    for target in statement.targets:
                        self.bind(target, value)
                        if isinstance(target, ast.Name):
                            prompts.named(
                                statement.value, value, target.id, self.symbol, self.conditions
                            )
                        candidate = self.literal_path(statement.value)
                        if isinstance(target, ast.Name) and candidate is not None:
                            self.paths[target.id] = candidate
                elif isinstance(statement, ast.AnnAssign):
                    value = self.expr(statement.value)
                    if isinstance(value, str):
                        prompts.binding_text[id(statement.value)] = value
                    self.bind(statement.target, value)
                    if isinstance(statement.target, ast.Name) and statement.value is not None:
                        prompts.named(
                            statement.value, value, statement.target.id, self.symbol, self.conditions
                        )
                elif isinstance(statement, ast.AugAssign):
                    if isinstance(statement.target, ast.Name):
                        old, new = self.env.get(statement.target.id), self.expr(statement.value)
                        self.env[statement.target.id] = (
                            old + new
                            if isinstance(statement.op, ast.Add)
                            and type(old) is type(new)
                            and isinstance(old, (str, list))
                            else placeholder(statement.target.id)
                        )
                elif isinstance(statement, ast.Expr):
                    self.expr(statement.value)
                elif isinstance(statement, ast.Return):
                    value = self.expr(statement.value)
                    self.returns.append(value)
                    if statement.value is not None:
                        prompts.named(
                            statement.value, value, self.symbol, self.symbol, self.conditions,
                            returned=True,
                        )
                    self.return_conditions.append(" and ".join(self.conditions) or "return path")
                elif isinstance(statement, ast.If):
                    prior = dict(self.env)
                    test = statement.test
                    true_rejects, false_rejects = (
                        self.rejects(statement.body),
                        self.rejects(statement.orelse),
                    )
                    true_start, false_start = dict(prior), dict(prior)
                    if (
                        isinstance(test, ast.Compare)
                        and len(test.ops) == 1
                        and isinstance(test.left, ast.Name)
                        and (
                            isinstance(test.ops[0], ast.NotIn)
                            and true_rejects
                            or isinstance(test.ops[0], ast.In)
                            and false_rejects
                        )
                    ):
                        name = test.left.id
                        original = prior.get(name, placeholder(name))
                        validated = operation(
                            "validate",
                            value=original,
                            allowed=self.expr(test.comparators[0]),
                            source=self.ref(statement),
                            condition="not (" + self.text(test) + ")"
                            if isinstance(test.ops[0], ast.NotIn)
                            else self.text(test),
                        )
                        surviving = (
                            false_start if isinstance(test.ops[0], ast.NotIn) else true_start
                        )
                        for alias, value in prior.items():
                            if alias == name or is_dynamic(original) and value == original:
                                surviving[alias] = validated
                    self.env = true_start
                    self.conditions.append(self.text(statement.test))
                    self.walk(statement.body)
                    true_env = dict(self.env)
                    self.env = false_start
                    self.conditions[-1] = "not (" + self.text(statement.test) + ")"
                    self.walk(statement.orelse)
                    false_env = dict(self.env)
                    self.conditions.pop()
                    self.env = (
                        false_env
                        if true_rejects and not false_rejects
                        else true_env
                        if false_rejects and not true_rejects
                        else {
                            key: self.choice(
                                true_env.get(key), false_env.get(key), self.text(statement.test)
                            )
                            for key in sorted(prior.keys() | true_env.keys() | false_env.keys())
                        }
                    )

                elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                    prior = dict(self.env)
                    self.loop_depth += 1
                    expression = self.text(
                        statement.iter
                        if isinstance(statement, (ast.For, ast.AsyncFor))
                        else statement.test
                    )
                    self.conditions.append("loop: " + expression)
                    self.walk(statement.body)
                    self.conditions.pop()
                    self.loop_depth -= 1
                    self.env = {
                        key: value
                        if key in prior and value == prior[key]
                        else placeholder("loop_" + key)
                        for key, value in self.env.items()
                    }
                    self.walk(statement.orelse)
                elif isinstance(statement, ast.Match):
                    prior = dict(self.env)
                    branches = []
                    for case in statement.cases:
                        self.env = dict(prior)
                        self.conditions.append(
                            "match "
                            + self.text(statement.subject)
                            + " case "
                            + self.text(case.pattern)
                        )
                        self.walk(case.body)
                        self.conditions.pop()
                        branches.append(dict(self.env))
                    all_keys = set(prior).union(*(set(branch) for branch in branches))
                    self.env = {
                        key: branches[0].get(key, prior.get(key))
                        if branches
                        and all(
                            branch.get(key, prior.get(key)) == branches[0].get(key, prior.get(key))
                            for branch in branches
                        )
                        else placeholder("branch_" + key)
                        for key in all_keys
                    }
                elif isinstance(statement, (ast.Try, ast.TryStar)):
                    prior = dict(self.env)
                    self.walk(statement.body)
                    self.walk(statement.orelse)
                    success = dict(self.env)
                    for handler in statement.handlers:
                        self.env = dict(prior)
                        self.conditions.append(
                            "except " + (self.text(handler.type) if handler.type else "Exception")
                        )
                        self.walk(handler.body)
                        self.conditions.pop()
                        if not self.rejects(handler.body):
                            success = {
                                name: self.choice(
                                    success.get(name),
                                    self.env.get(name),
                                    "try completed without exception",
                                )
                                for name in success.keys() | self.env.keys()
                            }
                    self.env = success
                    self.walk(statement.finalbody)
                elif isinstance(statement, (ast.With, ast.AsyncWith)):
                    for item in statement.items:
                        self.expr(item.context_expr)
                        if (
                            isinstance(item.context_expr, ast.Call)
                            and isinstance(item.context_expr.func, ast.Attribute)
                            and item.context_expr.func.attr == "open"
                            and isinstance(item.optional_vars, ast.Name)
                        ):
                            candidate = self.literal_path(item.context_expr.func.value)
                            if candidate is not None:
                                self.paths[item.optional_vars.id] = candidate
                    self.walk(statement.body)

    global_body = Body("<module>", {})
    global_body.walk(tree.body)
    paths.update(global_body.paths)
    globals_ = {
        key: value
        for key, value in global_body.env.items()
        if not (isinstance(value, str) and value.startswith("{{steps."))
    }
    module_global_names.update(globals_)

    def add_function(
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        prefix: str = "",
        closure: dict[str, Any] | None = None,
    ) -> None:
        symbol = prefix + node.name
        params = [arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
        if node.args.kwarg:
            params.append(node.args.kwarg.arg)
        body = Body(symbol, {**globals_, **(closure or {})}, params)
        defaults: dict[str, Any] = {}
        for param, value in zip(
            (node.args.posonlyargs + node.args.args)[-len(node.args.defaults) :]
            if node.args.defaults
            else [],
            node.args.defaults,
        ):
            defaults[param.arg] = body.expr(value)
        for param, value in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if value is not None:
                defaults[param.arg] = body.expr(value)
        body.walk(node.body)
        decorators = [body.text(d) for d in node.decorator_list]
        label = symbol
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr
                in {"get", "post", "put", "delete", "patch", "route", "task", "job"}
            ):
                route_path = body.expr(decorator.args[0]) if decorator.args else symbol
                label = decorator.func.attr.upper() + " " + str(route_path)
        functions.append(
            {
                "symbol": symbol,
                "name": node.name,
                "label": label,
                "file": relative,
                "line": node.lineno,
                "end_line": node.end_lineno,
                "params": params,
                "var_keyword": node.args.kwarg.arg if node.args.kwarg else None,
                "defaults": defaults,
                "return_dependencies": return_dependencies(node, params),
                "calls": body.calls,
                "return": body.returns[0]
                if len(body.returns) == 1
                else operation(
                    "choice",
                    alternatives=[
                        {"value": value, "condition": condition}
                        for value, condition in zip(body.returns, body.return_conditions)
                    ],
                )
                if body.returns
                else None,
                "notes": body.notes,
                "decorators": decorators,
                "assignments": {
                    key: value for key, value in body.env.items() if key.startswith("self.")
                },
                "imports": {
                    alias.asname or alias.name: "." * statement.level
                    + (statement.module or "")
                    + "."
                    + alias.name
                    for statement in ast.walk(node)
                    if isinstance(statement, ast.ImportFrom)
                    for alias in statement.names
                },
            }
        )
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add_function(child, symbol + ".", body.env)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_function(node)
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add_function(method, node.name + ".")
    if global_body.calls:
        functions.append(
            {
                "symbol": "<module>",
                "name": "<module>",
                "label": relative,
                "file": relative,
                "line": 1,
                "end_line": len(source.splitlines()),
                "params": [],
                "defaults": {},
                "calls": global_body.calls,
                "return": None,
                "notes": [],
                "decorators": [],
            }
        )
    prompts.finish()
    from airoute._catalog_assets import catalog_assets

    catalog_assets(prompts, path, root, dependencies)
    component_exports = prompts.exported_helpers()
    return {
        "language": "python",
        "prompt_components": list(prompts.components.values()),
        "prompt_component_bound": prompts.bounded,
        "component_exports": component_exports,
        "component_imports": {alias: name.rsplit(".", 1) for alias, name in imports.items() if "." in name},
        "functions": functions,
        "imports": imports,
        "globals": globals_,
        "global_name_initializers": {
            name: values[0].id
            for (owner, name), values in prompts.definitions.items()
            if owner == "<module>" and len(values) == 1 and isinstance(values[0], ast.Name)
        },
        "global_lines": {
            target.id: node.lineno
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Name)
        },
        "classes": {
            node.name: {
                "fields": {
                    statement.target.id: global_body.expr(statement.value)
                    if statement.value
                    else placeholder(statement.target.id)
                    for statement in node.body
                    if isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                },
                "params": [
                    statement.target.id
                    for statement in node.body
                    if isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                ],
            }
            for node in tree.body
            if isinstance(node, ast.ClassDef)
        },
        "dependencies": dependencies,
        "parse_warnings": [],
    }
