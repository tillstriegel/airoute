"""Semantic JS/TS source fragments. This walk never changes frontend calls or values."""

import re

from airoute._fragment_parts import bind_parts, render_parts
from airoute._prompt_components import MAX_COMPONENTS, MAX_TEXT
from airoute._source import TOKEN, is_dynamic, stable_id, redact

FUNCTIONS = {"function_declaration", "generator_function_declaration", "function_expression", "arrow_function", "method_definition"}
TRANSPARENT = {"parenthesized_expression", "as_expression", "non_null_expression", "await_expression", "satisfies_expression"}


class JavascriptComponents:
    def __init__(self, file, tree, raw, decode):
        self.file, self.raw, self.decode = file, raw, decode
        self.components = {}
        self.imports, self.exports = {}, {}
        self.scopes = {0: {"parent": None, "symbol": "<module>", "bindings": {}}}
        self.scope, self.conditions, self.parents = {}, {}, {}
        self.functions, self.returns = {}, {}
        self.semantic_functions = set()
        self.formals = set()
        self.nodes = []
        self.bounded = False
        self.budget = 40_000
        self.seen = set()
        self.index(tree.root_node, 0, (), 0)

    def text(self, node, limit=None):
        if node is None:
            return ""
        end = node.end_byte if limit is None else min(node.end_byte, node.start_byte + limit * 4)
        return self.raw[node.start_byte:end].decode("utf-8", errors="replace")[:limit]

    def ref(self, node):
        scope = self.scope.get(node.id, 0)
        return {"file": self.file, "line": node.start_point.row + 1, "symbol": self.scopes[scope]["symbol"]}

    def hole(self, node):
        return [{"hole": redact(self.text(node, 80))}]

    def combine(self, left, right):
        if len(left) + len(right) > 4096:
            self.bounded = True
            return left[:4095] + [{"hole":"parts_bound"}]
        if left and right and isinstance(left[-1], str) and isinstance(right[0], str):
            text = left[-1] + right[0]
            if len(text) > MAX_TEXT:
                self.bounded = True
                return left[:-1] + [text[:MAX_TEXT], {"hole":"source_text_bound"}]
            return left[:-1] + [text] + right[1:]
        return left + right

    def declare(self, scope, name, value):
        self.scopes[scope]["bindings"].setdefault(name, []).append(value)

    def index(self, node, scope, conditions, depth):
        if len(self.nodes) >= 100_000 or depth > 64:
            self.bounded = True
            return
        if node.type in FUNCTIONS or node.type in {"statement_block", "for_statement", "for_in_statement", "catch_clause"}:
            parent = self.parents.get(node.id)
            name = self.text(node.child_by_field_name("name"))
            if not name and parent and parent.type == "variable_declarator":
                name = self.text(parent.child_by_field_name("name"))
            symbol = self.scopes[scope]["symbol"]
            if node.type in FUNCTIONS:
                name = name or "callback_" + str(node.start_point.row + 1)
                symbol = name if symbol == "<module>" else symbol + "." + name
                if parent and parent.type != "variable_declarator" and node.child_by_field_name("name"):
                    self.declare(scope, name, node)
                self.functions[node.id] = node
            self.scopes[node.id] = {"parent": scope, "symbol": symbol, "bindings": {}}
            scope = node.id
            if node.type in FUNCTIONS:
                parameters = node.child_by_field_name("parameters")
                parameters = parameters.named_children if parameters else [node.child_by_field_name("parameter")]
                for param in parameters:
                    if param is None:
                        continue
                    pattern = param.child_by_field_name("pattern") or param.child_by_field_name("left") or param
                    for child in self.walk(pattern, 128):
                        if child.type in {"identifier", "shorthand_property_identifier_pattern"}:
                            self.declare(scope, self.text(child), None)
                            self.formals.add((scope, self.text(child)))
        self.scope[node.id] = scope
        self.conditions[node.id] = list(conditions)
        self.nodes.append(node)
        if node.type == "variable_declarator":
            target, value = node.child_by_field_name("name"), node.child_by_field_name("value")
            owner = scope
            parent = self.parents.get(node.id)
            if parent and parent.type == "variable_declaration":
                while owner and owner not in self.functions:
                    owner = self.scopes[owner]["parent"]
            if target and target.type == "identifier":
                self.declare(owner, self.text(target), value)
            elif target:
                for child in self.walk(target, 128):
                    if child.type in {"identifier", "shorthand_property_identifier_pattern"}:
                        self.declare(owner, self.text(child), None)
        if node.type == "catch_clause":
            parameter = node.child_by_field_name("parameter")
            if parameter:
                for child in self.walk(parameter, 128):
                    if child.type in {"identifier", "shorthand_property_identifier_pattern"}:
                        self.declare(scope, self.text(child), None)
        if node.type == "for_in_statement":
            target = node.child_by_field_name("left")
            if target and target.type == "identifier":
                self.declare(scope, self.text(target), None)
        if node.type in {"assignment_expression", "augmented_assignment_expression"}:
            target = node.child_by_field_name("left")
            if target and target.type == "identifier":
                # Mutation is source evidence, not a new effective lexical value.
                owner = scope
                name = self.text(target)
                while owner and name not in self.scopes[owner]["bindings"]:
                    owner = self.scopes[owner]["parent"]
                self.declare(owner, name, None)
        if node.type == "return_statement":
            owner = scope
            while owner and owner not in self.functions:
                owner = self.scopes[owner]["parent"]
            if owner and node.named_children:
                self.returns.setdefault(owner, []).append(node.named_children[0])
        if node.type == "arrow_function":
            body = node.child_by_field_name("body")
            if body and body.type != "statement_block":
                self.returns.setdefault(node.id, []).append(body)
        continuation = list(conditions)
        for child in node.named_children:
            self.parents[child.id] = node
            branch = list(continuation)
            if node.type in {"if_statement", "ternary_expression"}:
                condition = self.text(node.child_by_field_name("condition"), 300)
                if child == node.child_by_field_name("consequence"):
                    branch.append(condition)
                elif child == node.child_by_field_name("alternative"):
                    branch.append("not (" + condition + ")")
            if node.type in {"for_statement", "for_in_statement", "while_statement", "do_statement"}:
                if child == node.child_by_field_name("body"):
                    branch.append("loop: " + self.text(node.child_by_field_name("condition") or node.child_by_field_name("right"), 200))
            if node.type in FUNCTIONS and self.scopes[scope]["symbol"].split(".")[-1].startswith("callback_"):
                branch.append("callback invocation/count unconfirmed")
            self.index(child, scope, branch, depth + 1)
            if node.type in {"statement_block", "program"} and child.type == "if_statement":
                body = child.child_by_field_name("consequence")
                if body and (body.type == "return_statement" or body.type == "statement_block" and len(body.named_children) == 1 and body.named_children[0].type == "return_statement") and not child.child_by_field_name("alternative"):
                    continuation.append("not (" + self.text(child.child_by_field_name("condition"), 300) + ")")

    def walk(self, node, bound=4096):
        pending = [node]
        count = 0
        while pending and count < bound:
            item = pending.pop()
            count += 1
            yield item
            pending.extend(reversed(item.named_children))
        if pending:
            self.bounded = True

    def lookup(self, node, name):
        scope = self.scope.get(node.id, 0)
        while scope is not None:
            values = self.scopes[scope]["bindings"].get(name)
            if values is not None:
                target = values[0] if len(values) == 1 else None
                if target is not None and target.type not in FUNCTIONS and target.start_byte > node.start_byte and self.scopes[scope]["symbol"] == self.ref(node)["symbol"]:
                    return None, True
                return target, True
            scope = self.scopes[scope]["parent"]
        return None, False

    def untouched_formal(self, node, name):
        scope = self.scope.get(node.id, 0)
        while scope is not None:
            values = self.scopes[scope]["bindings"].get(name)
            if values is not None:
                return (scope, name) in self.formals and values == [None]
            scope = self.scopes[scope]["parent"]
        return False

    def params(self, node):
        params = node.child_by_field_name("parameters")
        params = params.named_children if params else [node.child_by_field_name("parameter")]
        return [self.text(p.child_by_field_name("pattern") or p.child_by_field_name("left") or p) for p in params if p is not None]

    def read(self, node, seen=(), parameters=()):
        self.budget -= 1
        if node is None:
            return []
        if self.budget < 0 or len(seen) > 16 or node.id in seen:
            self.bounded = True
            return self.hole(node)
        seen = (*seen, node.id)
        kind = node.type
        if kind == "string":
            literal = self.text(node, MAX_TEXT + 2)
            truncated = len(literal.encode("utf-8")) < node.end_byte - node.start_byte
            self.bounded |= truncated
            return [self.decode(literal[1:-1]), *([{"hole":"source_text_bound"}] if truncated else [])]
        if kind == "template_string":
            parts = []
            for child in node.named_children:
                if child.type == "template_substitution":
                    parts.extend(self.read(child.named_children[0], seen, parameters))
                else:
                    literal = self.decode(self.text(child, MAX_TEXT))
                    if parts and isinstance(parts[-1], str) and len(parts[-1]) + len(literal) <= MAX_TEXT:
                        parts[-1] += literal
                    else:
                        parts.append(literal)
                if len(parts) > 4096:
                    self.bounded = True
                    return self.hole(node)
            return parts
        if kind in TRANSPARENT:
            return self.read(node.named_children[0], seen, parameters) if node.named_children else []
        if kind in {"identifier", "shorthand_property_identifier"}:
            name = self.text(node)
            target, bound = self.lookup(node, name)
            if target is not None and target.type not in FUNCTIONS:
                return self.read(target, seen, parameters)
            if name in parameters and bound and self.untouched_formal(node, name):
                return [{"parameter": name}]
            if not bound and name in self.imports:
                return [{"binding": name}]
            return self.hole(node)
        if kind == "binary_expression" and self.text(node.child_by_field_name("operator")) == "+":
            left = self.read(node.child_by_field_name("left"), seen, parameters)
            right = self.read(node.child_by_field_name("right"), seen, parameters)
            if any(isinstance(p, str) for p in left + right):
                return self.combine(left, right)
            return self.hole(node)
        if kind == "call_expression":
            fn = node.child_by_field_name("function")
            arguments = node.child_by_field_name("arguments")
            args = [a for a in arguments.named_children if a.type != "comment"] if arguments else []
            if len(args) > 32 or any(a.type == "spread_element" for a in args):
                self.bounded = True
                return self.hole(node)
            if fn.type == "identifier":
                name = self.text(fn)
                target, bound = self.lookup(fn, name)
                if target is not None and target.type in FUNCTIONS:
                    returns = self.returns.get(target.id, [])
                    if len(returns) == 1:
                        parts = self.read(returns[0], seen, self.params(target))
                        values = {p: self.read(a, seen, parameters) for p, a in zip(self.params(target), args)}
                        return bind_parts(parts, values)
                if not bound and name in self.imports:
                    return [{"call": name, "arguments": [self.read(a, seen, parameters) for a in args]}]
            if fn.type == "member_expression":
                method = self.text(fn.child_by_field_name("property"))
                if method in {"trim", "trimStart", "trimEnd"}:
                    return self.read(fn.child_by_field_name("object"), seen, parameters)
                if method == "concat":
                    return self.read(fn.child_by_field_name("object"), seen, parameters) + [p for a in args for p in self.read(a, seen, parameters)]
        return self.hole(node)

    def fields(self, node):
        result = {}
        for pair in node.named_children:
            if pair.type == "pair":
                key = pair.child_by_field_name("key")
                name = self.text(key)
                if key.type == "string":
                    name = self.decode(name[1:-1])
                result[name] = pair.child_by_field_name("value")
            elif pair.type == "shorthand_property_identifier":
                result[self.text(pair)] = pair
        return result

    def origin(self, node, seen=()):
        if node.id in seen or len(seen) >= 16:
            return node
        if node.type in {"identifier", "shorthand_property_identifier"}:
            target, _ = self.lookup(node, self.text(node))
            if target is not None and target.type not in FUNCTIONS:
                return self.origin(target, (*seen, node.id))
        if node.type == "call_expression":
            fn = node.child_by_field_name("function")
            if fn and fn.type == "identifier":
                target, _ = self.lookup(fn, self.text(fn))
                if target is not None and target.type in FUNCTIONS and len(self.returns.get(target.id, [])) == 1:
                    return self.origin(self.returns[target.id][0], (*seen, node.id))
        return node

    def order(self, node):
        owner = self.parents.get(node.id)
        message = False
        for _ in range(8):
            if owner is None or owner.type in FUNCTIONS:
                break
            if owner.type == "object" and "role" in self.fields(owner):
                message = True
            if owner.type == "call_expression":
                fn = owner.child_by_field_name("function")
                if fn and fn.type == "member_expression":
                    method = self.text(fn.child_by_field_name("property"))
                    if method in {"push", "unshift", "splice"}:
                        args = owner.child_by_field_name("arguments").named_children
                        return [{"source": self.ref(owner), "operation": {"push":"append", "unshift":"prepend", "splice":"splice"}[method], "unit":"messages" if message else "unknown", "target":self.text(fn.child_by_field_name("object"), 160), "index_expression":self.text(args[0], 160) if method == "splice" and args else "", "relative_position":"end" if method == "push" else "start" if method == "unshift" else "", "conditions":self.conditions.get(owner.id, []), "evidence":[self.text(owner, 300)]}]
            if owner.type in {"assignment_expression", "augmented_assignment_expression", "binary_expression", "template_string"}:
                sequence = [self.text(c.named_children[0], 120) for c in owner.named_children if c.type == "template_substitution" and c.named_children] if owner.type == "template_string" else []
                return [{"source":self.ref(owner), "operation":"concatenate", "unit":"text", "target":self.text(owner.child_by_field_name("left"), 160), "sequence":sequence, "conditions":self.conditions.get(owner.id, []), "evidence":[self.text(owner, 300)]}]
            owner = self.parents.get(owner.id)
        return []

    def add(self, node, kind, role="", use=None, parts=None, composition=""):
        parts = self.read(node) if parts is None else parts
        template, literal, bounded = render_parts(parts)
        self.bounded |= bounded
        if not template or len(self.components) >= MAX_COMPONENTS:
            self.bounded |= len(self.components) >= MAX_COMPONENTS
            return
        origin = self.origin(node)
        source = self.ref(origin)
        use = use or node
        identity = stable_id(source, kind, role, parts, composition, prefix="prompt")
        entry = {"source":self.ref(use), "conditions":self.conditions.get(node.id, []), "operation":"source construction; runtime inclusion unconfirmed", "order":self.order(node), "route_ids":[]}
        if identity in self.components:
            if entry not in self.components[identity]["uses"]:
                self.components[identity]["uses"].append(entry)
            return
        self.components[identity] = {"id":identity, "kind":kind, "role":role, "template":template, "source":source, "is_static":not is_dynamic(template), "variables":sorted(set(TOKEN.findall(template))), "char_count":len(template), "literal_char_count":literal, "extraction":"source_scaffold", "composition":composition, "uses":[entry], "_parts":parts}

    def discover(self, node, kind="source_fragment", role="", use=None, depth=0):
        if node is None:
            return
        use = use or node
        key = (node.id, role, use.id)
        if key in self.seen:
            return
        self.seen.add(key)
        self.budget -= 1
        if self.budget < 0 or depth > 16:
            self.bounded = True
            return
        if node.type in {"identifier", "shorthand_property_identifier"}:
            target, _ = self.lookup(node, self.text(node))
            if target is not None:
                self.discover(target, kind, role, use, depth + 1)
            else:
                self.add(node, kind, role, use)
            return
        if node.type in FUNCTIONS:
            self.semantic_functions.add(node.id)
            for returned in self.returns.get(node.id, []):
                self.discover(returned, kind, role, use, depth + 1)
            return
        parts = self.read(node)
        _, literal, _ = render_parts(parts)
        if literal or any(isinstance(p, dict) and ("binding" in p or "call" in p) for p in parts):
            self.add(node, kind, role, use, parts)
        if node.type == "call_expression":
            fn = node.child_by_field_name("function")
            if fn.type == "identifier":
                target, _ = self.lookup(fn, self.text(fn))
                if target is not None and target.type in FUNCTIONS:
                    self.semantic_functions.add(target.id)
                    for returned in self.returns.get(target.id, []):
                        self.discover(returned, kind, role, use, depth + 1)
            elif fn.type == "member_expression":
                method = self.text(fn.child_by_field_name("property"))
                if method in {"reduce", "map", "forEach", "filter", "trim", "replace", "join"}:
                    self.discover(fn.child_by_field_name("object"), kind, role, use, depth + 1)
                    args = node.child_by_field_name("arguments")
                    for arg in args.named_children if args else []:
                        if arg.type in FUNCTIONS:
                            self.discover(arg, kind, role, use, depth + 1)
            return
        if node.type in {"object", "array", "member_expression", "ternary_expression", *TRANSPARENT}:
            if node.type == "object":
                fields = self.fields(node)
                message_role = fields.get("role")
                if message_role and message_role.type == "string":
                    role = self.decode(self.text(message_role)[1:-1])
                    kind = "instruction" if role in {"system", "developer"} else "message"
                for name, child in fields.items():
                    if name in {"text", "content", "prompt", "userMessage", "promptPrefixParts", "promptPrefixPart"}:
                        self.discover(child, kind, role, use, depth + 1)
            else:
                for child in node.named_children:
                    self.discover(child, kind, role, use, depth + 1)

    def collect(self):
        # Import/re-export proof is syntax metadata, separate from frontend imports.
        semantic_functions = set()
        for node in self.nodes:
            if node.type == "object":
                fields = self.fields(node)
                if {"userMessage", "promptPrefixPart"} <= fields.keys() or {"prompt", "promptPrefixParts"} <= fields.keys():
                    scope = self.scope[node.id]
                    while scope and scope not in self.functions:
                        scope = self.scopes[scope]["parent"]
                    if scope:
                        semantic_functions.add(scope)
        for node in self.nodes:
            if node.type not in {"import_statement", "export_statement"}:
                continue
            module = node.child_by_field_name("source")
            if not module and node.type == "export_statement":
                for child in self.walk(node, 256):
                    if child.type == "export_specifier":
                        name = self.text(child.child_by_field_name("name"))
                        alias = self.text(child.child_by_field_name("alias")) or name
                        if alias != name:
                            self.exports[alias] = {"local":name}
            if module:
                module = self.decode(self.text(module)[1:-1])
                for child in self.walk(node, 256):
                    if child.type in {"import_specifier", "export_specifier"}:
                        name = self.text(child.child_by_field_name("name"))
                        alias = self.text(child.child_by_field_name("alias")) or name
                        if node.type == "import_statement":
                            self.imports[alias] = [module, name]
                        else:
                            self.exports[alias] = {"reexport":[module, name]}
        for name, values in self.scopes[0]["bindings"].items():
            if len(self.exports) >= 256:
                self.bounded = True
                break
            if len(values) != 1 or values[0] is None:
                continue
            node = values[0]
            if node.type in FUNCTIONS:
                returns = self.returns.get(node.id, [])
                if len(returns) == 1 and returns[0].type in {"string", "template_string", "binary_expression"}:
                    self.exports[name] = {"parameters":self.params(node), "parts":self.read(returns[0], parameters=self.params(node)), "source":self.ref(returns[0]), "conditions":self.conditions.get(returns[0].id, [])}
            elif node.type in {"string", "template_string", "binary_expression", "identifier"}:
                self.exports[name] = {"parts":self.read(node), "source":self.ref(self.origin(node))}
        for node in self.nodes:
            if self.budget < 0:
                self.bounded = True
                break
            if node.type == "object":
                fields = self.fields(node)
                role = fields.get("role")
                role = self.decode(self.text(role)[1:-1]) if role and role.type == "string" else ""
                if role in {"system", "developer", "user", "assistant", "tool"} and "content" in fields:
                    self.discover(fields["content"], "instruction" if role in {"system", "developer"} else "message", role, node)
                if "model" in fields:
                    for key in ("instructions", "system", "prompt", "input", "messages"):
                        if key in fields:
                            self.discover(fields[key], "instruction" if key in {"instructions", "system"} else "message", "system" if key in {"instructions", "system"} else "user", node)
                if "name" in fields and "parameters" in fields:
                    group = stable_id(self.file, node.start_byte, prefix="composition")
                    self.add(node, "tool_schema", parts=[self.text(node, MAX_TEXT)], composition=group)
                    for child in self.walk(node):
                        if child.type == "pair" and self.text(child.child_by_field_name("key")).strip("\"'") == "description":
                            self.add(child.child_by_field_name("value"), "tool_description" if self.parents.get(child.id) == node else "parameter_description", composition=group)
            if node.type == "variable_declarator":
                name = self.text(node.child_by_field_name("name"))
                value = node.child_by_field_name("value")
                snake = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
                named_instruction = re.search(r"system.*(?:message|prompt)|instructions?|guidance|runtime_context.*template|(?:^|_)prompt(?:_template)?$", snake, re.I)
                if value and value.type not in FUNCTIONS and named_instruction:
                    _, literal, _ = render_parts(self.read(value))
                    if literal >= 40:
                        self.discover(value, "prompt_template")
            if node.type in FUNCTIONS:
                symbol = self.scopes[node.id]["symbol"].split(".")[-1]
                if re.match(r"(?:build|append|augment|insert).*Prompt(?:Block|State)?$", symbol) or node.id in semantic_functions:
                    self.discover(node, "prompt_template")
                    for child in self.walk(node):
                        if child.type in {"assignment_expression", "augmented_assignment_expression"}:
                            target = self.text(child.child_by_field_name("left"))
                            if re.search(r"prompt|message", target, re.I):
                                self.discover(child.child_by_field_name("right"), "source_fragment")
        for child in self.nodes:
            scope = self.scope[child.id]
            while scope and scope not in self.functions:
                scope = self.scopes[scope]["parent"]
            if scope not in self.semantic_functions or child.type != "call_expression":
                continue
            fn = child.child_by_field_name("function")
            if fn.type != "member_expression" or self.text(fn.child_by_field_name("property")) != "join":
                continue
            value = fn.child_by_field_name("object")
            if value.type == "call_expression":
                wrapper = value.child_by_field_name("function")
                if wrapper.type == "member_expression" and self.text(wrapper.child_by_field_name("property")) == "filter":
                    value = wrapper.child_by_field_name("object")
            if value.type == "array" and 2 <= len(value.named_children) <= 32:
                if len(self.components) >= MAX_COMPONENTS:
                    self.bounded = True
                    break
                record = {"source":self.ref(child), "operation":"sequence", "unit":"text", "target":"helper return", "sequence":[self.text(item, 120) for item in value.named_children], "conditions":self.conditions.get(child.id, []), "evidence":[self.text(child, 600)]}
                identity = stable_id(record, prefix="prompt_order")
                self.components[identity] = {"id":identity, "kind":"source_order", "template":"", "char_count":0, "source":self.ref(child), "uses":[{"source":self.ref(child), "operation":"source text assembly; backend consumption and runtime inclusion unconfirmed", "order":[record]}]}
        return {"prompt_components":list(self.components.values()), "prompt_component_bound":self.bounded, "component_imports":self.imports, "component_exports":self.exports}
