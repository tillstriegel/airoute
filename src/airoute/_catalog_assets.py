"""Selected literal data from explicitly read JS catalogs; no target parser runs."""

import ast
import hashlib
import json
import re
from pathlib import Path

from airoute._source import normalize_unicode, redact, stable_id
from airoute._prompt_components import MAX_COMPONENTS, MAX_TEXT, _value_fits


class CatalogProjectionBound(ValueError):
    pass


def catalog_assets(collector, path, root, dependencies):
    calls = {}
    fields = {}
    iterators = {}

    def item_alias(node, target, owner, seen=()):
        if not isinstance(node, ast.Name) or id(node) in seen or len(seen) >= 8:
            return False
        if node.id == target:
            return True
        values = collector.source_definitions(node.id, owner)
        if not values or len(values) != 1 or collector.symbols[id(values[0])] != owner:
            return False
        return item_alias(values[0], target, owner, (*seen, id(node)))

    for node in {id(n):n for n in collector.parents.values()}.values():
        owner = collector.node_scopes.get(id(node), "<module>")
        if isinstance(node, ast.Call):
            calls.setdefault(owner, []).append(node)
        if isinstance(node, ast.JoinedStr) and owner in collector.semantic_functions:
            loops = []
            parent = collector.parents.get(id(node))
            while parent is not None and not isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if isinstance(parent, ast.For) and isinstance(parent.target, ast.Name):
                    loops.append(parent)
                parent = collector.parents.get(id(parent))
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    for attribute in (n for n in ast.walk(part.value) if isinstance(n, ast.Attribute)):
                        for loop in loops:
                            if item_alias(attribute.value, loop.target.id, owner):
                                key = (owner, id(loop))
                                fields.setdefault(key, set()).add(attribute.attr)
                                iterators[key] = loop.iter
                                break

    def iterator_functions(expression, owner):
        found, seen = set(), set()
        pending = [(expression, owner, 0)]
        while pending and len(seen) < 4096:
            node, scope, depth = pending.pop()
            if id(node) in seen or depth > 16:
                continue
            seen.add(id(node))
            if isinstance(node, ast.Name):
                values = collector.source_definitions(node.id, scope)
                if values and len(values) == 1:
                    pending.append((values[0], collector.symbols[id(values[0])], depth + 1))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                target = collector.local_function(node.func.id, scope)
                if target:
                    found.add(target)
            pending.extend((child, scope, depth + 1) for child in ast.iter_child_nodes(node))
        return found

    def source_path(node, scope, seen=()):
        if node is None or id(node) in seen or len(seen) > 16:
            return None
        seen = (*seen, id(node))
        if isinstance(node, ast.Name):
            if node.id == "__file__":
                return path
            values = collector.source_definitions(node.id, scope)
            return source_path(values[0], collector.symbols[id(values[0])], seen) if values and len(values) == 1 else None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return Path(node.value)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "Path" and len(node.args) == 1:
                return source_path(node.args[0], scope, seen)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "resolve" and not node.args:
                return source_path(node.func.value, scope, seen)
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            value = source_path(node.value, scope, seen)
            return value.parent if value else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents" and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int) and 0 <= node.slice.value < 16:
            value = source_path(node.value.value, scope, seen)
            return value.parents[node.slice.value] if value and len(value.parents) > node.slice.value else None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left, right = source_path(node.left, scope, seen), source_path(node.right, scope, seen)
            return left / right if left is not None and right is not None else None
        return None

    for key, names in fields.items():
        owner = key[0]
        if len(names) < 2:
            continue
        seeds = iterator_functions(iterators[key], owner)
        reachable, queue = set(), [(name, 0) for name in seeds]
        while queue and len(reachable) < 128:
            current, level = queue.pop()
            if current in reachable or level > 8:
                continue
            reachable.add(current)
            for call in calls.get(current, []):
                if isinstance(call.func, ast.Name):
                    target = collector.local_function(call.func.id, current)
                    if target:
                        queue.append((target, level + 1))
        markers = set()
        for function in reachable:
            for node in ast.walk(collector.functions[function]):
                if not isinstance(node, ast.Name):
                    continue
                values = collector.source_definitions(node.id, function)
                if values and len(values) == 1 and isinstance(values[0], ast.Constant) and isinstance(values[0].value, str):
                    match = re.search(r"\b([A-Za-z_$][\w$]*)\s*=\s*Object\.freeze\(\[", values[0].value)
                    if match:
                        markers.add(match[1])
        if not markers:
            continue
        pending, visited = [(name, 0) for name in seeds], set()
        while pending and len(visited) < 128:
            scope, depth = pending.pop()
            if scope in visited or depth > 8:
                continue
            visited.add(scope)
            for call in calls.get(scope, []):
                if isinstance(call.func, ast.Name):
                    target = collector.local_function(call.func.id, scope)
                    if target:
                        pending.append((target, depth + 1))
                if not isinstance(call.func, ast.Attribute) or call.func.attr != "read_text":
                    continue
                candidate = source_path(call.func.value, scope)
                if candidate is None:
                    continue
                candidate = path.parent / candidate if not candidate.is_absolute() else candidate
                try:
                    if candidate.is_symlink() or any(p.is_symlink() for p in candidate.parents if p.is_relative_to(root)) or not candidate.resolve().is_relative_to(root):
                        continue
                    if candidate.suffix not in {".js", ".ts", ".tsx"} or candidate.stat().st_size > MAX_TEXT:
                        continue
                    candidate = candidate.resolve()
                    data = candidate.read_bytes()
                    file = candidate.relative_to(root).as_posix()
                    dependencies[file] = hashlib.sha256(data).hexdigest()
                    projection = project_javascript(data, names, candidate.suffix, markers)
                    if not projection:
                        continue
                    for line, rows in projection:
                        if len(collector.components) >= MAX_COMPONENTS:
                            collector.bounded = True
                            break
                        if not _value_fits(rows):
                            collector.bounded = True
                            continue
                        text, _ = normalize_unicode(redact(json.dumps(rows, ensure_ascii=False, separators=(",", ":"))))
                        if len(text) > MAX_TEXT:
                            collector.bounded = True
                            continue
                        source = {"file":file, "line":line}
                        identity = stable_id(source, owner, sorted(names), prefix="catalog")
                        fields_text = ", ".join(sorted({key for row in rows for key in row}))
                        collector.components[identity] = {"id":identity, "kind":"catalog_data", "template":text, "source":source, "is_static":True, "char_count":len(text), "composition":identity, "uses":[{"source":collector.ref(call, scope), "conditions":[f"source dependency of {owner}; filtering, gates, derived links and output cap unconfirmed"], "operation":f"referenced catalog source data; selected fields: {fields_text}; projected JSON size is not runtime catalog size", "route_ids":[]}]}
                except (OSError, UnicodeError):
                    continue
                except (ValueError, TypeError, RecursionError, OverflowError):
                    collector.bounded = True


def project_javascript(data, fields, suffix, bindings):
    from tree_sitter import Language, Parser
    import tree_sitter_javascript
    import tree_sitter_typescript
    from airoute._javascript_scan import _decode_string

    grammar = tree_sitter_typescript.language_tsx() if suffix == ".tsx" else tree_sitter_typescript.language_typescript() if suffix == ".ts" else tree_sitter_javascript.language()
    tree = Parser(Language(grammar)).parse(data)
    if tree.root_node.has_error:
        return []

    def text(node):
        return data[node.start_byte:node.end_byte].decode("utf-8")

    literal_work = 4096

    def literal(node, depth=0):
        nonlocal literal_work
        literal_work -= 1
        if literal_work < 0 or depth > 32:
            raise CatalogProjectionBound("Catalog literal bound reached")
        if node.type == "string" and node.end_byte - node.start_byte <= MAX_TEXT:
            return _decode_string(text(node)[1:-1])
        if node.type == "array" and len(node.named_children) > 256:
            raise CatalogProjectionBound("Catalog literal array bound reached")
        if node.type == "array":
            values = [literal(c, depth + 1) for c in node.named_children if c.type != "comment"]
            return values if all(isinstance(v, str) for v in values) else None
        return None

    results = []
    pending, budget = [tree.root_node], 100_000
    while pending and budget:
        node = pending.pop()
        budget -= 1
        if node.type == "variable_declarator":
            name = node.child_by_field_name("name")
            if name is None or text(name) not in bindings:
                continue
            value = node.child_by_field_name("value")
            if value is None or value.type != "call_expression" or text(value.child_by_field_name("function")) != "Object.freeze":
                continue
            arguments = value.child_by_field_name("arguments").named_children
            if len(arguments) != 1 or arguments[0].type != "array":
                continue
            node = arguments[0]
        elif node.type not in {"program", "export_statement", "lexical_declaration", "variable_declaration"}:
            continue
        if node.type == "array" and len(node.named_children) > 512:
            raise CatalogProjectionBound("Catalog row bound reached")
        if node.type == "array" and all(c.type in {"object", "comment"} for c in node.named_children):
            rows = []
            for child in node.named_children:
                row = {}
                for pair in child.named_children:
                    if pair.type != "pair":
                        continue
                    key = text(pair.child_by_field_name("key")).strip("\"'")
                    if key in fields:
                        value = literal(pair.child_by_field_name("value"))
                        if value is not None:
                            row[key] = value
                if len(row) >= 2:
                    rows.append(row)
            if rows:
                results.append((node.start_point.row + 1, rows))
            continue
        pending.extend(reversed(node.named_children))
    if pending:
        raise CatalogProjectionBound("Catalog syntax bound reached")
    return results
