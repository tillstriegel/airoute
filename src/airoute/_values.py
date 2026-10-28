"""Bounded symbolic values. These records describe source; they never execute it."""

from __future__ import annotations

import json
import re
from typing import Any

from airoute._source import TOKEN, is_dynamic, placeholder
from airoute.models import InputOption, RequestInput, SourceRef

TAG = "__airoute_value__"


def contains_operation(value: Any, kind: str | None = None) -> bool:
    pending = [value]
    seen = set()
    while pending:
        item = pending.pop()
        if not isinstance(item, (dict, list)) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, dict):
            if item.get(TAG) and (kind is None or item[TAG] == kind):
                return True
            pending.extend(item.values())
        else:
            pending.extend(item)
    return False


def request_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) and TAG not in value else {"__dynamic_payload__": value}


def operation(kind: str, **values: Any) -> dict[str, Any]:
    if kind == "function":
        return {TAG: kind, **values}
    pending = list(values.values())
    remaining = 2048
    while pending:
        remaining -= 1
        if remaining < 0:
            tracked = influence(list(values.values()), values.get("source", {}))
            return {
                TAG: "bound",
                "reason": "Symbolic value exceeds 2048 nodes; alternatives remain unknown.",
                "dependencies": tracked["dependencies"] if tracked else [],
            }
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return {TAG: kind, **values}


def influence(values: list[Any], source: dict[str, Any]) -> Any:
    """Retain evidenced input dependence without inventing an effective value."""
    pending = list(values)
    inputs = {}
    remaining = 4096
    while pending and remaining:
        remaining -= 1
        item = pending.pop()
        if isinstance(item, dict):
            if item.get(TAG) == "input":
                inputs[(str(item["key"]), json.dumps(item.get("source"), sort_keys=True))] = item
            elif item.get(TAG) == "influence":
                pending.extend(item["dependencies"])
            else:
                pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return (
        {TAG: "influence", "dependencies": list(inputs.values()), "source": source}
        if inputs
        else None
    )


def raw(value: Any) -> Any:
    while isinstance(value, dict) and value.get(TAG) == "source":
        value = value["value"]
    return value


def sourced(value: Any, source: dict[str, Any]) -> Any:
    return {TAG: "source", "value": value, "source": source}


def folded(value: Any, dependencies: Any) -> Any:
    """Keep source review metadata when a symbolic expression becomes concrete."""
    pending = [dependencies]
    sources = []
    seen = set()
    while pending:
        item = pending.pop()
        if isinstance(item, (dict, list)):
            if id(item) in seen:
                continue
            seen.add(id(item))
        if isinstance(item, dict):
            if item.get(TAG) == "source":
                sources.append(item)
                pending.append(item["value"])
            else:
                pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    if not sources:
        return value
    references = {}
    for source in sources:
        for ref in [source["source"], *source.get("references", [])]:
            references[json.dumps(ref, sort_keys=True)] = ref
    return {
        TAG: "source",
        "value": value,
        "source": sources[0]["source"],
        "references": list(references.values()),
        "unicode_issue": any(source.get("unicode_issue") for source in sources),
    }


def reduce_value(value: dict[str, Any]) -> Any:
    kind = value.get(TAG)
    if kind == "interpolate":
        rendered = []
        total = 0
        for part in value["parts"]:
            if isinstance(part, str):
                text = part
            else:
                item, spec = materialize(part["value"]), materialize(part.get("spec", ""))
                if (
                    isinstance(part["value"], str)
                    and TOKEN.search(part["value"])
                    and not part.get("conversion")
                    and not spec
                ):
                    rendered.append(part["value"])
                    total += len(part["value"])
                    if total > 200000:
                        return value
                    continue
                if (
                    is_dynamic(item)
                    or not isinstance(spec, str)
                    or is_dynamic(spec)
                    or len(spec) > 128
                    or "{" in spec
                    or "}" in spec
                ):
                    return value
                widths = [int(number) for number in re.findall(r"\d+", spec)]
                if any(number > 200000 for number in widths):
                    return value

                def size(item, depth=0):
                    if depth > 16:
                        return 200001
                    if isinstance(item, str):
                        return len(item) * 6 + 2
                    if isinstance(item, int):
                        return item.bit_length() * 30103 // 100000 + 3
                    if isinstance(item, dict):
                        return 2 + sum(
                            size(k, depth + 1) + size(v, depth + 1) + 4 for k, v in item.items()
                        )
                    if isinstance(item, list):
                        return 2 + sum(size(v, depth + 1) + 2 for v in item)
                    return 64

                if size(item) + sum(widths) + total > 200000:
                    return value
                try:
                    conversion = part.get("conversion", "")
                    if conversion:
                        item = {"s": str, "r": repr, "a": ascii}[conversion](item)
                    text = format(item, spec)
                except (ValueError, TypeError, KeyError):
                    return value
            total += len(text)
            if total > 200000:
                return value
            rendered.append(text)
        return folded("".join(rendered), value["parts"])
    if kind == "replace":
        original = raw(value["value"])
        if isinstance(original, dict) and "__airoute_class__" in original:
            return {**original, **value["changes"]}
        return value
    if kind == "merge":
        left, right = raw(value["left"]), raw(value["right"])
        if (
            isinstance(left, dict)
            and isinstance(right, dict)
            and TAG not in left
            and TAG not in right
        ):
            return {**left, **right}
        return value
    if kind == "get":
        container, key = raw(value["container"]), materialize(value["key"])
        if isinstance(container, dict) and container.get(TAG) == "unknown":
            # An unknown alternative has no effective fields to reconstruct.
            # Keep its input dependence compact so it cannot erase a known
            # mapping alternative when the combined expression is bounded.
            return influence(
                [value["container"], value["key"], value.get("default")], value.get("source", {})
            ) or operation("unknown", source=value.get("source"))
        if isinstance(container, dict) and container.get(TAG) == "choice":
            return operation(
                "choice",
                alternatives=[
                    {
                        **alternative,
                        "value": reduce_value({**value, "container": alternative["value"]}),
                    }
                    for alternative in container["alternatives"]
                ],
            )
        if isinstance(container, dict) and TAG not in container and not is_dynamic(key):
            if str(key) not in container and "default" not in value:
                return operation("missing", key=key, source=value.get("source"))
            selected = container.get(str(key), value.get("default"))
            return (
                {**value["container"], "value": selected}
                if isinstance(value["container"], dict) and value["container"].get(TAG) == "source"
                else selected
            )
        if isinstance(container, list) and str(key).isdigit() and int(key) < len(container):
            return container[int(key)]
        if isinstance(container, dict) and container.get(TAG) == "request":
            return operation(
                "input", key=key, default=value.get("default"), source=value.get("source")
            )
        if isinstance(container, dict) and TAG not in container:
            lookup = operation(
                "lookup",
                mapping=value["container"],
                key=value["key"],
                default=value.get("default"),
                has_fallback="default" in value,
                source=value.get("source"),
            )
            if lookup.get(TAG) == "bound":
                tracked = influence([value["key"]], value.get("source", {}))
                if tracked:
                    # Keep a finite, actually consulted mapping while bounding
                    # the unresolved key expression. This remains influence.
                    lookup = operation(
                        "lookup",
                        mapping=value["container"],
                        key=tracked,
                        default=value.get("default"),
                        has_fallback="default" in value,
                        source=value.get("source"),
                    )
            return lookup
        return value
    return value


def materialize(value: Any) -> Any:
    """Only one statically fixed value may become an executable request field."""
    if isinstance(value, list):
        return [materialize(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get(TAG)
    if kind == "source":
        return materialize(value["value"])
    if kind == "interpolate":
        parts = []
        for part in value["parts"]:
            if isinstance(part, str):
                parts.append(part)
            else:
                item = materialize(part["value"])
                parts.append(
                    item
                    if isinstance(item, str) and not part.get("conversion") and not part.get("spec")
                    else placeholder("formatted_value")
                )
        return (
            "".join(parts) if sum(map(len, parts)) <= 200000 else placeholder("runtime_interpolate")
        )
    if kind:
        return placeholder("runtime_" + kind)
    if "__airoute_class__" in value:
        return placeholder("object_" + value["__airoute_class__"].rsplit(".", 1)[-1])
    return {key: materialize(item) for key, item in value.items()}


def describe(field: str, value: Any, source: SourceRef) -> RequestInput:
    record = RequestInput(field=field, sources=[source])
    keys: set[str] = set()
    sources: list[SourceRef] = [source]
    evidence: list[str] = []
    derived = False

    def visit(item: Any, conditions: list[str] | None = None) -> tuple[str, list[InputOption], Any]:
        nonlocal derived
        conditions = conditions or []
        if isinstance(item, dict) and item.get(TAG):
            kind = item[TAG]
            ref = item.get("source")
            if isinstance(ref, dict) and ref.get("file"):
                sources.append(SourceRef.model_validate(ref))
            if kind == "source":
                sources.extend(SourceRef.model_validate(ref) for ref in item.get("references", []))
                return visit(item["value"], conditions)
            if kind == "input":
                keys.add(str(item["key"]))
                evidence.append(
                    "Request field read with a source-defined fallback; server input does not prove UI visibility or validation."
                )
                return "freeform", [], materialize(item.get("default"))
            if kind == "validate":
                prior_state, prior_options, default = visit(item["value"], conditions)
                allowed = raw(item["allowed"])
                if isinstance(allowed, dict) and TAG not in allowed:
                    allowed = list(allowed)
                if isinstance(allowed, list) and not is_dynamic(allowed):
                    if prior_state == "finite":
                        allowed = [
                            entry
                            for entry in allowed
                            if any(option.value == entry for option in prior_options)
                        ]
                    record.choice_scope = "backend"
                    evidence.append(
                        "A rejecting guard constrains accepted backend values; this is not evidence of UI options."
                    )
                    return (
                        "finite",
                        [
                            InputOption(value=entry, conditions=conditions + [item["condition"]])
                            for entry in allowed
                        ],
                        default,
                    )
                return "unknown", [], default
            if kind == "lookup":
                key_state, key_options, default_input = visit(item["key"], conditions)
                mapping = raw(item["mapping"])
                if isinstance(item["mapping"], dict) and item["mapping"].get(TAG) == "source":
                    sources.append(SourceRef.model_validate(item["mapping"]["source"]))
                    sources.extend(
                        SourceRef.model_validate(ref)
                        for ref in item["mapping"].get("references", [])
                    )
                finite_keys = key_state == "finite"
                candidates = (
                    [(option.value, option.conditions) for option in key_options]
                    if finite_keys
                    else [(key, conditions) for key in mapping]
                )
                options, child_states = [], []
                for key, key_conditions in candidates:
                    if str(key) in mapping:
                        child = mapping[str(key)]
                    elif item.get("has_fallback", False):
                        child = item.get("default")
                        key_conditions = key_conditions + ["unmapped input uses fallback"]
                    else:
                        # Subscription raises for missing keys; it does not send
                        # a fabricated None provider value.
                        continue
                    state, values, _ = visit(child, key_conditions)
                    child_states.append(state)
                    options.extend(
                        option.model_copy(update={"input_value": key}) for option in values
                    )
                if not finite_keys and item.get("has_fallback", False):
                    state, values, _ = visit(
                        item.get("default"), conditions + ["unmapped input uses fallback"]
                    )
                    child_states.append(state)
                    options.extend(values)
                complete = all(state == "finite" for state in child_states)
                evidence.append(
                    "Finite mapping constrains provider values; mapping keys are accepted candidates, not a verified UI option list."
                )
                if record.choice_scope != "backend":
                    record.choice_scope = "candidates"
                partial_key = key_state in {"unknown", "partial"}
                if partial_key:
                    evidence.append(
                        "Mapping candidates are conditional: runtime normalization, overrides and modality filters remain unresolved. This is not a complete per-call accepted set."
                    )
                return (
                    "finite" if complete and not partial_key else "partial",
                    options,
                    materialize(mapping.get(str(default_input), item.get("default"))),
                )
            if kind == "choice":
                options = []
                states = []
                defaults = []
                for alternative in item["alternatives"]:
                    state, values, default = visit(
                        alternative["value"], conditions + [alternative["condition"]]
                    )
                    states.append(state)
                    options.extend(values)
                    defaults.append(default)
                state = (
                    "partial"
                    if any(s in {"unknown", "partial"} for s in states)
                    else "freeform"
                    if "freeform" in states
                    else "finite"
                )
                return (
                    state,
                    options,
                    defaults[0] if defaults and all(d == defaults[0] for d in defaults) else None,
                )
            # Unknown transforms retain the input evidence without pretending to resolve their output.
            if kind == "influence":
                derived = True
                evidence.append(
                    "An explicit source dependency preserves input influence; the effective value is not reconstructed."
                )
            if kind == "transform":
                derived = True
                evidence.append(
                    f"Value passes through {item['name']}; the effective runtime result remains unresolved."
                )
            for child in item.values():
                if isinstance(child, (dict, list)):
                    visit(child, conditions)
            return "unknown", [], None
        if isinstance(item, (dict, list)):
            children = item.values() if isinstance(item, dict) else item
            for child in children:
                visit(child, conditions)
        concrete = materialize(item)
        if is_dynamic(concrete):
            if isinstance(concrete, str) and any(
                token.startswith("steps.") for token in TOKEN.findall(concrete)
            ):
                derived = True
            return "unknown", [], None
        return "finite", [InputOption(value=concrete, conditions=conditions)], concrete

    state, options, default = visit(value)
    record.input_keys = sorted(keys)
    record.completeness = state
    record.options = list(
        {json.dumps(option.model_dump(), sort_keys=True): option for option in options}.values()
    )
    record.default = default
    record.sources = list({(ref.file, ref.line, ref.symbol): ref for ref in sources}.values())
    record.evidence = list(dict.fromkeys(evidence))
    record.origin = (
        "request"
        if keys
        else "derived"
        if derived
        else "config"
        if len(record.sources) > 1 and state == "finite"
        else "literal"
        if state == "finite"
        else "unresolved"
    )
    return record
