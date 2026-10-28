"""Conservative source order witnesses. No runtime sequence is reconstructed."""

import ast
import re

ORDER_BUDGET = 40_000


class _OrderBound(Exception):
    pass


def python_order(collector):
    events = {}
    work = 0

    def charge():
        nonlocal work
        if work >= ORDER_BUDGET:
            raise _OrderBound
        work += 1

    try:
        _collect_order(collector, events, charge)
    except _OrderBound:
        collector.bounded = True
    collector.order_work = work
    return events


def _collect_order(collector, events, charge):
    scopes = {}
    nodes, candidates, calls, comprehensions = {}, [], [], []
    for node in collector.parents.values():
        if id(node) in nodes:
            continue
        charge()
        nodes[id(node)] = node
        scope = collector.node_scopes.get(id(node), "<module>")
        scopes.setdefault(scope, []).append(node)
        if isinstance(node, ast.Call):
            calls.append(node)
        if isinstance(node, ast.ListComp):
            comprehensions.append(node)
        if isinstance(node, (ast.Call, ast.Return, ast.For)):
            candidates.append(node)

    def walk(node):
        for child in ast.walk(node):
            charge()
            yield child

    text_cache = {}

    def text(node, limit=300):
        if node is None:
            return ""
        if id(node) in text_cache:
            return text_cache[id(node)][:limit]
        try:
            for count, _ in enumerate(walk(node)):
                if count >= 2048:
                    collector.bounded = True
                    return "source expression exceeds display bound"
            result = ast.unparse(node)[:600]
        except (ValueError, RecursionError, OverflowError):
            collector.bounded = True
            result = "source expression exceeds display bound"
        text_cache[id(node)] = result
        return result[:limit]

    def event(node, operation, target, **fields):
        symbol = collector.node_scopes.get(id(node), "<module>")
        return {"source":collector.ref(node, symbol), "operation":operation, "target":target, "unit":"unknown", "conditions":collector.node_conditions.get(id(node), []), "evidence":[text(node, 600)], **fields}

    unit_cache = {}

    def unit(node):
        if id(node) in unit_cache:
            return unit_cache[id(node)]
        charge()
        result = "unknown"
        if isinstance(node, ast.Dict):
            pairs = {k.value:v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            if "role" in pairs and "content" in pairs:
                result = "messages"
            elif isinstance(pairs.get("type"), ast.Constant) and pairs["type"].value == "text" and "text" in pairs:
                result = "text_blocks"
        elif isinstance(node, ast.ListComp):
            result = unit(node.elt)
        unit_cache[id(node)] = result
        return result

    target_units = {}
    for call in calls:
        charge()
        if isinstance(call.func, ast.Attribute) and call.func.attr in {"append", "extend"} and call.args:
            kind = unit(call.args[-1])
            if kind != "unknown":
                scope = collector.node_scopes.get(id(call), "<module>")
                target_units.setdefault((scope, text(call.func.value, 160)), set()).add(kind)

    typed_comprehensions = {}
    for node in comprehensions:
        charge()
        kind = unit(node.elt)
        if kind == "unknown":
            continue
        scope = collector.node_scopes.get(id(node))
        for generator in node.generators:
            if isinstance(generator.iter, ast.Name):
                key = (scope, generator.iter.id)
                previous = typed_comprehensions.get(key)
                typed_comprehensions[key] = ("unknown", node) if previous and previous[0] != kind else (kind, node)
    consumers = {}
    for call in calls:
        charge()
        if not isinstance(call.func, ast.Name):
            continue
        assignment = collector.parents.get(id(call))
        if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1 or not isinstance(assignment.targets[0], ast.Name):
            continue
        scope = collector.node_scopes.get(id(call))
        consumer = typed_comprehensions.get((scope, assignment.targets[0].id))
        target = collector.local_function(call.func.id, scope)
        if consumer and target:
            kind, comprehension = consumer
            previous = consumers.get(target)
            consumers[target] = ("unknown", []) if previous and previous[0] != kind else (kind, [text(call), text(comprehension, 600)])

    def dominates(before, after):
        parent = collector.parents.get(id(before))
        child = after
        while child is not None and collector.parents.get(id(child)) is not parent:
            charge()
            child = collector.parents.get(id(child))
        if child is None or parent is None:
            return False
        for name in ("body", "orelse", "finalbody"):
            statements = getattr(parent, name, [])
            if isinstance(statements, list) and before in statements and child in statements:
                return statements.index(before) < statements.index(child)
        return False

    role_readers = {}

    def role_test(expression, expected, target, index, symbol, rejecting=False):
        for compare in walk(expression):
            if not isinstance(compare, ast.Compare) or len(compare.ops) != 1 or len(compare.comparators) != 1:
                continue
            if not isinstance(compare.ops[0], ast.NotEq if rejecting else ast.Eq) or not isinstance(compare.comparators[0], ast.Constant) or compare.comparators[0].value != expected:
                continue
            value = compare.left
            if not isinstance(value, ast.Call):
                continue
            if isinstance(value.func, ast.Attribute) and value.func.attr == "get" and value.args and isinstance(value.args[0], ast.Constant) and value.args[0].value == "role":
                item = value.func.value
            elif isinstance(value.func, ast.Name) and len(value.args) == 1:
                helper = collector.local_function(value.func.id, symbol)
                function = collector.functions.get(helper)
                if function and id(function) not in role_readers:
                    role_readers[id(function)] = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "role" for n in walk(function))
                if not function or not role_readers[id(function)]:
                    continue
                item = value.args[0]
            else:
                continue
            if isinstance(item, ast.Name):
                values = collector.source_definitions(item.id, symbol)
                item = values[0] if values and len(values) == 1 else item
            if isinstance(item, ast.Subscript) and text(item.value) == target and text(item.slice) == index:
                return True
        return False

    for node in candidates:
        charge()
        symbol = collector.node_scopes.get(id(node), "<module>")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"append", "extend", "insert"}:
            target = text(node.func.value, 160)
            item = node.args[-1] if node.args else None
            kind = unit(item) if item is not None else "unknown"
            if kind == "unknown" and not re.search(r"message|history|prompt|parts", target, re.I):
                continue
            operation = "insert" if node.func.attr == "insert" else "append"
            index = node.args[0] if operation == "insert" and node.args else None
            records = [event(node, operation, target, unit=kind, index_expression=text(index), relative_position="end" if operation == "append" else "start" if isinstance(index, ast.Constant) and index.value == 0 else "")]
            if isinstance(index, ast.Name):
                earlier = []
                for candidate in scopes.get(symbol, []):
                    charge()
                    if getattr(candidate, "lineno", node.lineno) < node.lineno:
                        earlier.append(candidate)
                zero = any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == index.id for t in n.targets) and isinstance(n.value, ast.Constant) and n.value.value == 0 and dominates(n, node) for n in earlier)
                loops = [n for n in earlier if isinstance(n, ast.While) and index.id in text(n.test) and target in text(n)]
                leading = None
                for loop in loops:
                    charge()
                    if not dominates(loop, node):
                        continue
                    increments = [n for n in walk(loop) if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == index.id and isinstance(n.op, ast.Add) and isinstance(n.value, ast.Constant) and n.value.value == 1]
                    guards = [n for n in walk(loop) if isinstance(n, ast.If) and any(isinstance(c, ast.Break) for c in n.body)]
                    positive = role_test(loop.test, "system", target, index.id, symbol)
                    rejecting = any(role_test(g.test, "system", target, index.id, symbol, rejecting=True) for g in guards)
                    if zero and increments and (positive or rejecting):
                        leading = loop
                if leading:
                    records[0].update(relative_position="after leading system messages", unit="messages")
                    records[0]["evidence"].append(text(leading, 600))
                    user_loop = None
                    for loop in earlier:
                        charge()
                        if not isinstance(loop, ast.For) or loop.lineno <= leading.lineno or not isinstance(loop.target, ast.Name):
                            continue
                        if not isinstance(loop.iter, ast.Call) or text(loop.iter.func) != "range" or not loop.iter.args or text(loop.iter.args[0]) != index.id:
                            continue
                        if not dominates(loop, node):
                            continue
                        for branch in (n for n in walk(loop) if isinstance(n, ast.If)):
                            assigns = [n for n in branch.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == index.id for t in n.targets)]
                            if role_test(branch.test, "user", target, loop.target.id, symbol) and any(isinstance(n, ast.Break) for n in branch.body) and len(assigns) == 1 and text(assigns[0].value) == loop.target.id + " + 1":
                                user_loop = loop
                    if user_loop:
                        first = {**records[0], "relative_position":"after first user message", "conditions":[*records[0]["conditions"], "if user scan finds a match"], "evidence":[*records[0]["evidence"], text(user_loop, 600)]}
                        records[0] = {**records[0], "conditions":[*records[0]["conditions"], "if user scan finds no match"]}
                        records.insert(0, first)
                    else:
                        changed = [n for n in earlier if getattr(n, "lineno", 0) > leading.end_lineno and (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == index.id for t in n.targets) or isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == index.id)]
                        if changed:
                            records[0]["relative_position"] = ""
                            records[0]["evidence"].extend(text(n) for n in changed[:4])
            events[id(node)] = records
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.List) and len(node.value.elts) == 3:
            items = node.value.elts
            if not all(isinstance(item, ast.Starred) for item in items):
                continue
            left, middle, right = (item.value for item in items)
            if not (isinstance(left, ast.Subscript) and isinstance(right, ast.Subscript) and isinstance(left.slice, ast.Slice) and isinstance(right.slice, ast.Slice) and isinstance(left.slice.upper, ast.Name) and isinstance(right.slice.lower, ast.Name) and text(left.value) == text(right.value) and left.slice.upper.id == right.slice.lower.id and left.slice.lower is None and right.slice.upper is None):
                continue
            target, index = text(left.value), left.slice.upper
            record = event(node, "insert", target, unit="messages", index_expression=index.id, evidence=[text(node), "inserted source expression: " + text(middle)])
            definitions = collector.source_definitions(index.id, symbol)
            records = [record]
            if definitions and len(definitions) == 1 and isinstance(definitions[0], ast.IfExp):
                choice = definitions[0]
                condition = text(choice.test)
                if text(choice.body) == f"len({target}) - 1" and text(choice.orelse) == f"len({target})" and f"{target}[-1]" in condition and "== 'user'" in condition and (not isinstance(choice.test, ast.BoolOp) or isinstance(choice.test.op, ast.And)):
                    records = [{**record, "relative_position":"before final user message", "conditions":[*record["conditions"], condition], "evidence":[*record["evidence"], text(choice)]}, {**record, "relative_position":"end", "conditions":[*record["conditions"], "not (" + condition + ")"], "evidence":[*record["evidence"], text(choice)]}]
            events[id(node)] = records
        elif isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
            definitions = collector.source_definitions(node.iter.id, symbol)
            if not definitions or len(definitions) != 1 or not isinstance(definitions[0], (ast.Tuple, ast.List)):
                continue
            values = definitions[0].elts
            if not values or len(values) > 64 or not all(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in values):
                continue
            appends = [n for n in walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in {"append", "extend"}]
            targets = [n.func.value for n in appends]
            units = {unit(n.args[-1]) for n in appends if n.args}
            for target in targets:
                units.update(target_units.get((symbol, text(target, 160)), set()))
            units.discard("unknown")
            known_unit = next(iter(units)) if len(units) == 1 else "unknown"
            consumer_evidence = []
            if known_unit == "unknown":
                known_unit, consumer_evidence = consumers.get(symbol, ("unknown", []))
            if known_unit == "unknown" and not any(re.search(r"prompt|parts|blocks|message", text(t), re.I) for t in targets):
                continue
            events[id(node)] = [event(node, "sequence", ", ".join(text(t) for t in targets), unit=known_unit, sequence=[v.value for v in values], evidence=[text(definitions[0]), text(node, 600), *consumer_evidence])]
    return events


def order_text(order):
    return "; ".join(
        f"{item.operation} {item.unit} in {item.target}"
        + (f" at {item.index_expression}" if item.index_expression else "")
        + (f" · {item.relative_position}" if item.relative_position else "")
        + (f" · sequence: {' → '.join(item.sequence)}" if item.sequence else "")
        + (f" · if {' and '.join(item.conditions)}" if item.conditions else "")
        + "; source order only, runtime inclusion unconfirmed"
        for item in order
    )
