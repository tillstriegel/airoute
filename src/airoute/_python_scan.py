"""Python AST frontend. All values are symbolic; application code never runs."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from airoute._source import is_dynamic, placeholder, redact, sink_kind, stable_id

MAX_LITERAL = 200_000


def parse_python(path: Path, root: Path, source: str) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    tree = ast.parse(source, filename=relative)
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
    functions: list[dict[str, Any]] = []

    class Body:
        def __init__(self, symbol: str, globals_: dict[str, Any], params: list[str] | None = None):
            self.symbol = symbol
            self.env = dict(globals_)
            self.env.update({name: placeholder(name) for name in (params or [])})
            self.calls: list[dict[str, Any]] = []
            self.conditions: list[str] = []
            self.loop_depth = 0
            self.returns: list[Any] = []
            self.notes: list[str] = []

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
                    not in {".txt", ".md", ".prompt", ".jinja", ".jinja2", ".j2"}
                    or candidate.stat().st_size > MAX_LITERAL
                ):
                    return None
                data = candidate.read_bytes()
                dependencies[candidate.relative_to(root).as_posix()] = hashlib.sha256(
                    data
                ).hexdigest()
                return redact(data.decode("utf-8"))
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
                        if isinstance(expanded, dict):
                            values.update(expanded)
                        else:
                            values["__dynamic_unpack__"] = expanded
                    else:
                        key_value = self.expr(key)
                        values[str(key_value)] = self.expr(value)
                return redact(values)
            if isinstance(node, ast.JoinedStr):
                pieces = []
                for part in node.values:
                    if isinstance(part, ast.FormattedValue):
                        if part.format_spec is not None or part.conversion != -1:
                            self.notes.append(
                                f"Formatted prompt conversion needs an explicit fixture at {relative}:{node.lineno}"
                            )
                        value = self.expr(part.value)
                        pieces.append(str(value))
                    else:
                        pieces.append(str(self.expr(part)))
                return "".join(pieces)[:MAX_LITERAL]
            if isinstance(node, ast.BinOp):
                left, right = self.expr(node.left), self.expr(node.right)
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
                return placeholder(self.text(node))
            if isinstance(node, ast.IfExp):
                self.notes.append(
                    f"Conditional value requires a fixture at {relative}:{node.lineno}: {self.text(node.test)}"
                )
                return placeholder("conditional_" + str(node.lineno))
            if isinstance(node, ast.Call):
                asset = self.read_asset(node)
                if asset is not None:
                    return asset
                callee = self.text(node.func)
                args = [self.expr(a) for a in node.args]
                kwargs: dict[str, Any] = {}
                for keyword in node.keywords:
                    value = self.expr(keyword.value)
                    if keyword.arg is None:
                        if isinstance(value, dict):
                            kwargs.update(value)
                        else:
                            kwargs["__dynamic_kwargs__"] = value
                    else:
                        kwargs[keyword.arg] = value
                if (
                    callee in {"str", "int", "float", "bool"}
                    and len(args) == 1
                    and not is_dynamic(args[0])
                ):
                    try:
                        return {"str": str, "int": int, "float": float, "bool": bool}[callee](
                            args[0]
                        )
                    except (ValueError, TypeError):
                        pass
                if (
                    callee in {"json.dumps", "json.JSONEncoder.encode"}
                    and args
                    and not is_dynamic(args[0])
                ):
                    return json.dumps(args[0], ensure_ascii=False)
                if callee == "dict":
                    return {**(args[0] if args and isinstance(args[0], dict) else {}), **kwargs}
                if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                    template = self.expr(node.func.value)
                    if isinstance(template, str):
                        import string

                        try:
                            fields = list(string.Formatter().parse(template))
                            if all(
                                not spec
                                and not conversion
                                and (
                                    name is None
                                    or name == ""
                                    or name.isdigit()
                                    or name.isidentifier()
                                )
                                for _, name, spec, conversion in fields
                            ):
                                return template.format(*args, **kwargs)[:MAX_LITERAL]
                        except (KeyError, IndexError, ValueError, AttributeError):
                            pass
                        self.notes.append(
                            f"Complex string formatting needs a fixture at {relative}:{node.lineno}"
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
                    request = body if isinstance(body, dict) else {"__dynamic_payload__": body}
                if "generate_content" in callee.lower() and args and "contents" not in request:
                    request["contents"] = args[0]
                kind = sink_kind(callee, request, url)
                event_id = stable_id(
                    relative, self.symbol, node.lineno, node.col_offset, prefix="event"
                )
                self.calls.append(
                    {
                        "id": event_id,
                        "callee": callee,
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

        def walk(self, statements: list[ast.stmt]) -> None:
            for statement in statements:
                if isinstance(statement, ast.Assign):
                    value = self.expr(statement.value)
                    for target in statement.targets:
                        self.bind(target, value)
                elif isinstance(statement, ast.AnnAssign):
                    self.bind(statement.target, self.expr(statement.value))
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
                    self.returns.append(self.expr(statement.value))
                elif isinstance(statement, ast.If):
                    prior = dict(self.env)
                    self.conditions.append(self.text(statement.test))
                    self.walk(statement.body)
                    true_env = dict(self.env)
                    self.env = dict(prior)
                    self.conditions[-1] = "not (" + self.text(statement.test) + ")"
                    self.walk(statement.orelse)
                    false_env = dict(self.env)
                    self.conditions.pop()
                    self.env = {
                        key: value if value == false_env.get(key) else placeholder("branch_" + key)
                        for key, value in {**prior, **true_env}.items()
                    }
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
                    self.walk(statement.body)
                    for handler in statement.handlers:
                        self.conditions.append(
                            "except " + (self.text(handler.type) if handler.type else "Exception")
                        )
                        self.walk(handler.body)
                        self.conditions.pop()
                    self.walk(statement.orelse)
                    self.walk(statement.finalbody)
                elif isinstance(statement, (ast.With, ast.AsyncWith)):
                    for item in statement.items:
                        self.expr(item.context_expr)
                    self.walk(statement.body)

    global_body = Body("<module>", {})
    global_body.walk(tree.body)
    globals_ = {
        key: value
        for key, value in global_body.env.items()
        if not (isinstance(value, str) and value.startswith("{{steps."))
    }

    def add_function(node: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        symbol = prefix + node.name
        params = [arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
        if node.args.kwarg:
            params.append(node.args.kwarg.arg)
        body = Body(symbol, globals_, params)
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
                "calls": body.calls,
                "return": body.returns[0] if len(body.returns) == 1 else None,
                "notes": body.notes,
                "decorators": decorators,
            }
        )
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add_function(child, symbol + ".")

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
    return {
        "language": "python",
        "functions": functions,
        "imports": imports,
        "globals": globals_,
        "dependencies": dependencies,
        "parse_warnings": [],
    }
