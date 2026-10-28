"""Tree-sitter JavaScript/TypeScript frontend; syntax trees, never JS execution."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from airoute._values import request_mapping

from airoute._source import (
    combine_surrogate_pairs,
    is_dynamic,
    placeholder,
    redact,
    sink_kind,
    stable_id,
)


JS_ESCAPE = re.compile(
    r"\\(?:u\{[0-9a-fA-F]+\}|u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}"
    r"|[0-3][0-7]{0,2}|[4-7][0-7]?|\r\n|[\s\S])"
)


def _decode_string(value: str) -> str:
    """Decode JS string/template contents without Python literal semantics."""

    def replace(match: re.Match[str]) -> str:
        escape = match[0][1:]
        if escape.startswith(("u", "x")) and len(escape) > 1:
            digits = escape[1:].removeprefix("{").removesuffix("}")
            codepoint = int(digits, 16)
            return chr(codepoint) if codepoint <= 0x10FFFF else match[0]
        if escape[0] in "01234567":
            return chr(int(escape, 8))
        return {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "b": "\b",
            "f": "\f",
            "v": "\v",
            "\n": "",
            "\r": "",
            "\r\n": "",
            "\u2028": "",
            "\u2029": "",
        }.get(escape, escape)

    # JS key equality uses UTF-16 semantics. Combine pairs before object
    # insertion so duplicate keys retain the last source value.
    return combine_surrogate_pairs(JS_ESCAPE.sub(replace, value))


def parse_javascript(path: Path, root: Path, source: str) -> dict[str, Any]:
    from tree_sitter import Language, Parser
    import tree_sitter_javascript
    import tree_sitter_typescript

    if path.suffix == ".tsx":
        language = Language(tree_sitter_typescript.language_tsx())
    elif path.suffix == ".ts":
        language = Language(tree_sitter_typescript.language_typescript())
    else:
        language = Language(tree_sitter_javascript.language())
    parser = Parser(language)
    raw = source.encode("utf-8")
    tree = parser.parse(raw)
    relative = path.relative_to(root).as_posix()
    imports: dict[str, str] = {}
    functions: list[dict[str, Any]] = []

    def text(node: Any) -> str:
        return raw[node.start_byte : node.end_byte].decode("utf-8") if node else ""

    def unquote(value: str) -> str:
        return _decode_string(value[1:-1])

    for statement in tree.root_node.named_children:
        if statement.type != "import_statement":
            continue
        module = unquote(text(statement.child_by_field_name("source")))
        for clause in statement.named_children:
            if clause.type != "import_clause":
                continue
            for child in clause.named_children:
                if child.type == "identifier":
                    imports[text(child)] = module
                elif child.type == "named_imports":
                    for spec in child.named_children:
                        name = text(spec.child_by_field_name("name"))
                        alias = text(spec.child_by_field_name("alias")) or name
                        imports[alias] = module + "." + name

    class Body:
        def __init__(self, symbol: str, globals_: dict[str, Any], params: list[str] | None = None):
            self.symbol = symbol
            self.env = {**globals_, **{name: placeholder(name) for name in (params or [])}}
            self.calls: list[dict[str, Any]] = []
            self.conditions: list[str] = []
            self.loop_depth = 0
            self.returns: list[Any] = []
            self.notes: list[str] = []

        def expr(self, node: Any) -> Any:
            if node is None:
                return None
            kind = node.type
            if kind in {"string", "string_fragment"}:
                return redact(unquote(text(node)) if kind == "string" else text(node))
            if kind == "number":
                try:
                    return (
                        float(text(node))
                        if "." in text(node)
                        else int(text(node), 0)
                        if text(node).startswith("0x")
                        else int(text(node))
                    )
                except ValueError:
                    return placeholder("number")
            if kind in {"true", "false", "null", "undefined"}:
                return {"true": True, "false": False, "null": None, "undefined": None}[kind]
            if kind in {"identifier", "shorthand_property_identifier"}:
                value = self.env.get(text(node), placeholder(text(node)))
                if isinstance(value, str) and value.startswith(
                    ("{{input.branch_", "{{input.loop_")
                ):
                    self.notes.append(
                        f"Context assembled through a branch or loop needs a fixture at {relative}:{node.start_point.row + 1}"
                    )
                return value
            if kind in {
                "await_expression",
                "parenthesized_expression",
                "as_expression",
                "non_null_expression",
            }:
                return self.expr(node.named_children[0]) if node.named_children else None
            if kind == "object":
                result: dict[str, Any] = {}
                for child in node.named_children:
                    if child.type == "pair":
                        key = text(child.child_by_field_name("key"))
                        if key.startswith(("'", '"')):
                            key = unquote(key)
                        result[key] = self.expr(child.child_by_field_name("value"))
                    elif child.type == "shorthand_property_identifier":
                        result[text(child)] = self.expr(child)
                    elif child.type == "spread_element":
                        expanded = self.expr(child.named_children[0])
                        if isinstance(expanded, dict):
                            result.update(expanded)
                        else:
                            result["__dynamic_unpack__"] = expanded
                return redact(result)
            if kind == "array":
                result = []
                for child in node.named_children:
                    if child.type == "spread_element":
                        item = self.expr(child.named_children[0])
                        if isinstance(item, list):
                            result.extend(item)
                        else:
                            self.notes.append(
                                f"Dynamic array expansion requires a fixture at {relative}:{node.start_point.row + 1}"
                            )
                            result.append(item)
                    elif child.type != "comment":
                        result.append(self.expr(child))
                return result
            if kind == "template_string":
                pieces = []
                for child in node.named_children:
                    if child.type == "template_substitution":
                        pieces.append(str(self.expr(child.named_children[0])))
                    else:
                        pieces.append(_decode_string(text(child)))
                return redact("".join(pieces)[:200_000])
            if kind == "binary_expression":
                left = self.expr(node.child_by_field_name("left"))
                right = self.expr(node.child_by_field_name("right"))
                operator = text(node.child_by_field_name("operator"))
                if (
                    operator == "+"
                    and type(left) is type(right)
                    and isinstance(left, (str, list, int, float))
                ):
                    return left + right
                return placeholder("expr_" + str(node.start_point.row + 1))
            if kind in {"member_expression", "subscript_expression"}:
                value = self.expr(node.child_by_field_name("object"))
                prop = node.child_by_field_name("property") or node.child_by_field_name("index")
                key = text(prop)
                if isinstance(value, str) and value.startswith("{{steps."):
                    if key not in {
                        "choices",
                        "message",
                        "content",
                        "output_text",
                        "text",
                        "output",
                        "data",
                        "0",
                    }:
                        self.notes.append(
                            f"Response field {key} needs explicit extraction at {relative}:{node.start_point.row + 1}"
                        )
                    return value
                if isinstance(value, dict) and key in value:
                    return value[key]
                if isinstance(value, str) and value.startswith("{{input.") and value.endswith("}}"):
                    return value[:-2] + "." + key + "}}"
                if isinstance(value, list) and key.isdigit() and int(key) < len(value):
                    return value[int(key)]
                return placeholder(text(node))
            if kind in {"call_expression", "new_expression"}:
                fn = node.child_by_field_name("function") or node.child_by_field_name("constructor")
                callee = text(fn)
                arg_node = node.child_by_field_name("arguments")
                args = (
                    [self.expr(a) for a in arg_node.named_children if a.type != "comment"]
                    if arg_node
                    else []
                )
                if callee in {"JSON.stringify", "JSON.parse"} and args:
                    if callee == "JSON.stringify":
                        return args[0]
                    if isinstance(args[0], str) and not is_dynamic(args[0]):
                        try:
                            return json.loads(args[0])
                        except ValueError:
                            pass
                if (
                    callee in {"openai", "anthropic", "google", "deepseek", "groq", "mistral"}
                    and args
                    and isinstance(args[0], str)
                ):
                    return args[0] if "/" in args[0] else callee + "/" + args[0]
                if callee.endswith(".concat") and fn and fn.type == "member_expression":
                    original = self.expr(fn.child_by_field_name("object"))
                    if (
                        isinstance(original, (str, list))
                        and args
                        and type(args[0]) is type(original)
                    ):
                        return original + args[0]
                request = request_mapping(args[0]) if args else {}
                url = args[0] if args and isinstance(args[0], str) else ""
                if callee == "fetch" and len(args) > 1 and isinstance(args[1], dict):
                    body = args[1].get("body")
                    request = request_mapping(body)
                elif callee.endswith(".post") and len(args) > 1 and isinstance(args[1], dict):
                    request = request_mapping(args[1])
                normalized = (
                    imports.get(callee, callee).rsplit(".", 1)[-1] if callee in imports else callee
                )
                sink = sink_kind(normalized, request, url)
                event_id = stable_id(
                    relative,
                    self.symbol,
                    node.start_point.row,
                    node.start_point.column,
                    prefix="event",
                )
                self.calls.append(
                    {
                        "id": event_id,
                        "callee": callee,
                        "args": args,
                        "kwargs": {},
                        "request": request,
                        "sink": sink,
                        "url": url,
                        "line": node.start_point.row + 1,
                        "end_line": node.end_point.row + 1,
                        "conditions": list(self.conditions),
                        "loop_depth": self.loop_depth,
                        "context_sources": [text(arg_node)[:1500]] if arg_node else [],
                    }
                )
                return "{{steps." + event_id + ".output}}"
            if kind in {"arrow_function", "function_expression"}:
                return placeholder("callback_" + str(node.start_point.row + 1))
            return placeholder("expr_" + str(node.start_point.row + 1))

        def walk(self, node: Any) -> None:
            if node is None:
                return
            kind = node.type
            if kind in {
                "program",
                "statement_block",
                "lexical_declaration",
                "variable_declaration",
                "export_statement",
            }:
                for child in node.named_children:
                    self.walk(child)
            elif kind == "variable_declarator":
                name = text(node.child_by_field_name("name"))
                value = node.child_by_field_name("value")
                if value and value.type not in {"arrow_function", "function_expression"}:
                    self.env[name] = self.expr(value)
            elif kind == "expression_statement":
                if node.named_children:
                    self.expr(node.named_children[0])
            elif kind == "return_statement":
                if node.named_children:
                    self.returns.append(self.expr(node.named_children[0]))
            elif kind == "if_statement":
                prior = dict(self.env)
                condition = text(node.child_by_field_name("condition"))
                self.conditions.append(condition)
                self.walk(node.child_by_field_name("consequence"))
                true_env = dict(self.env)
                self.env = dict(prior)
                self.conditions[-1] = "not " + condition
                alternate = node.child_by_field_name("alternative")
                if alternate:
                    for child in alternate.named_children:
                        self.walk(child)
                false_env = dict(self.env)
                self.env = {
                    key: value if value == false_env.get(key) else placeholder("branch_" + key)
                    for key, value in {**prior, **true_env}.items()
                }
                self.conditions.pop()
            elif kind in {"for_statement", "for_in_statement", "while_statement", "do_statement"}:
                prior = dict(self.env)
                self.loop_depth += 1
                self.conditions.append(
                    "loop: "
                    + text(
                        node.child_by_field_name("condition") or node.child_by_field_name("right")
                    )[:200]
                )
                self.walk(node.child_by_field_name("body"))
                self.conditions.pop()
                self.loop_depth -= 1
                self.env = {
                    key: value
                    if key in prior and value == prior[key]
                    else placeholder("loop_" + key)
                    for key, value in self.env.items()
                }
            elif kind == "switch_statement":
                self.notes.append(
                    f"Switch control flow needs explicit recipe conditions at {relative}:{node.start_point.row + 1}"
                )
                body = node.child_by_field_name("body")
                if body:
                    for case in body.named_children:
                        self.conditions.append(
                            "switch case: " + text(case.child_by_field_name("value"))
                        )
                        for child in case.named_children:
                            self.walk(child)
                        self.conditions.pop()
            elif kind == "try_statement":
                self.walk(node.child_by_field_name("body"))
                handler = node.child_by_field_name("handler")
                if handler:
                    self.conditions.append("catch")
                    self.walk(handler.child_by_field_name("body"))
                    self.conditions.pop()
                finalizer = node.child_by_field_name("finalizer")
                if finalizer:
                    for child in finalizer.named_children:
                        self.walk(child)

    global_body = Body("<module>", {})
    global_body.walk(tree.root_node)
    globals_ = {
        key: value
        for key, value in global_body.env.items()
        if not (isinstance(value, str) and value.startswith("{{steps."))
    }
    registered: set[tuple[int, str]] = set()

    def add_function(
        node: Any,
        name: str,
        prefix: str = "",
        label: str | None = None,
        decorators: list[str] | None = None,
    ) -> None:
        symbol = prefix + name
        if (node.start_byte, symbol) in registered:
            return
        registered.add((node.start_byte, symbol))
        params_node = node.child_by_field_name("parameters")
        params: list[str] = []
        defaults: dict[str, Any] = {}
        body = Body(symbol, globals_)
        if params_node:
            for parameter in params_node.named_children:
                pattern = (
                    parameter.child_by_field_name("pattern")
                    or parameter.child_by_field_name("left")
                    or parameter
                )
                name_ = text(pattern)
                if pattern.type not in {"identifier", "shorthand_property_identifier_pattern"}:
                    body.notes.append(
                        f"Destructured parameters need explicit bindings at {relative}:{parameter.start_point.row + 1}"
                    )
                    continue
                params.append(name_)
                default = parameter.child_by_field_name("value") or parameter.child_by_field_name(
                    "right"
                )
                if default:
                    defaults[name_] = body.expr(default)
        else:
            param = node.child_by_field_name("parameter")
            if param:
                params.append(text(param))
        body.env.update({name_: placeholder(name_) for name_ in params})
        content = node.child_by_field_name("body")
        if content and content.type == "statement_block":
            body.walk(content)
        elif content:
            body.returns.append(body.expr(content))
        functions.append(
            {
                "symbol": symbol,
                "name": name,
                "label": label or symbol,
                "file": relative,
                "line": node.start_point.row + 1,
                "end_line": node.end_point.row + 1,
                "params": params,
                "defaults": defaults,
                "calls": body.calls,
                "return": body.returns[0] if len(body.returns) == 1 else None,
                "notes": body.notes,
                "decorators": decorators or [],
            }
        )

    def collect(node: Any, prefix: str = "") -> None:
        if node.type in {
            "function_declaration",
            "generator_function_declaration",
            "method_definition",
        }:
            name = text(node.child_by_field_name("name"))
            add_function(node, name, prefix)
            return
        if node.type == "class_declaration":
            class_name = text(node.child_by_field_name("name"))
            body = node.child_by_field_name("body")
            if body:
                for child in body.named_children:
                    collect(child, class_name + ".")
            return
        if node.type == "variable_declarator":
            value = node.child_by_field_name("value")
            if value and value.type in {"arrow_function", "function_expression"}:
                add_function(value, text(node.child_by_field_name("name")), prefix)
                return
        if node.type == "call_expression":
            fn = text(node.child_by_field_name("function"))
            arguments = node.child_by_field_name("arguments")
            if fn.rsplit(".", 1)[-1] in {"get", "post", "put", "delete", "patch"} and arguments:
                args = arguments.named_children
                for child in args:
                    if child.type in {"arrow_function", "function_expression"}:
                        label = fn.rsplit(".", 1)[-1].upper() + " " + unquote(text(args[0]))
                        add_function(
                            child, "handler_" + str(child.start_point.row + 1), prefix, label, [fn]
                        )
                        return
        for child in node.named_children:
            collect(child, prefix)

    collect(tree.root_node)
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
    warnings = (
        [f"Syntax errors in {relative}; discovered routes may be incomplete."]
        if tree.root_node.has_error
        else []
    )
    from airoute._javascript_components import JavascriptComponents

    components = JavascriptComponents(relative, tree, raw, _decode_string).collect()
    return {
        **components,
        "language": "typescript" if path.suffix in {".ts", ".tsx"} else "javascript",
        "functions": functions,
        "imports": imports,
        "globals": globals_,
        "dependencies": {},
        "parse_warnings": warnings,
    }
