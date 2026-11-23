"""Deterministic, incremental discovery and interprocedural AI route tracing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any
from collections.abc import Callable
from time import perf_counter

import pathspec

from airoute._source import (
    TOKEN,
    UNICODE_KEY_COLLISION,
    is_dynamic,
    normalize_unicode,
    placeholder,
    prompt_parts,
    redact,
    route_is_bounded,
    stable_id,
    substitute,
)
from airoute.models import CallSite, Route, RouteEdge, ScanResult, SourceRef
from airoute._values import (
    TAG,
    contains_operation,
    describe,
    influence,
    materialize,
    operation,
    raw,
    request_mapping,
    sourced,
)

CACHE_VERSION = 21
MAX_ROUTE_EXPANSIONS = 512
MAX_ROUTE_CALLS = 256


def source_scope(file: str) -> str:
    parts = Path(file).parts
    if any(part in {"test", "tests", "__tests__"} for part in parts) or Path(file).name.startswith(
        "test_"
    ):
        return "test"
    if any(part in {"tools", "scripts", "examples", "benchmarks"} for part in parts):
        return "development"
    return "production"


SOURCE_EXTENSIONS = {".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}
IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".airoute",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    "coverage",
    ".tox",
    ".idea",
    ".vscode",
}
MAX_SOURCE_SIZE = 1_048_576


def _excluded_source_dir(name: str) -> bool:
    return name in IGNORE_DIRS or name.startswith(".env")


def _excluded_source_file(name: str) -> bool:
    return (
        name.startswith(".env")
        or name in {"secrets.py", "credentials.py"}
        or name.endswith((".min.js", ".d.ts"))
    )


def _gitignored(
    candidate: Path, ignore_specs: list[tuple[Path, pathspec.GitIgnoreSpec]], *, directory=False
) -> bool:
    matched = False
    for base, spec in ignore_specs:
        try:
            local = candidate.relative_to(base).as_posix() + ("/" if directory else "")
        except ValueError:
            continue
        result = spec.check_file(local)
        if result.include is not None:
            matched = bool(result.include)
    return matched


def _source_files(root: Path) -> tuple[list[Path], int]:
    files: list[Path] = []
    skipped = 0
    ignore_specs: list[tuple[Path, pathspec.GitIgnoreSpec]] = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        folder = Path(directory)
        ignore_file = folder / ".gitignore"
        if ignore_file.is_file() and not ignore_file.is_symlink():
            try:
                ignore_specs.append(
                    (
                        folder,
                        pathspec.GitIgnoreSpec.from_lines(
                            ignore_file.read_text(errors="replace").splitlines()
                        ),
                    )
                )
            except OSError:
                pass

        kept = []
        for name in sorted(dirs):
            candidate = folder / name
            if (
                _excluded_source_dir(name)
                or candidate.is_symlink()
                or _gitignored(candidate, ignore_specs, directory=True)
            ):
                skipped += 1
            else:
                kept.append(name)
        dirs[:] = kept
        for name in sorted(names):
            candidate = folder / name
            if candidate.suffix not in SOURCE_EXTENSIONS:
                continue
            if (
                candidate.is_symlink()
                or _excluded_source_file(name)
                or _gitignored(candidate, ignore_specs)
            ):
                skipped += 1
                continue
            try:
                if candidate.stat().st_size > MAX_SOURCE_SIZE:
                    skipped += 1
                    continue
            except OSError:
                skipped += 1
                continue
            files.append(candidate)
    return files, skipped


def _module(file: str) -> str:
    value = str(Path(file).with_suffix("")).replace("/", ".")
    return value.removesuffix(".__init__")


def _expand_unpack(
    value: Any, unresolved: list[str], *, _budget: list[int] | None = None, _depth: int = 0
) -> Any:
    _budget = [4096] if _budget is None else _budget
    _budget[0] -= 1
    if _budget[0] < 0 or _depth > 32:
        unresolved.append(
            "Symbolic value bound reached (4096 nodes / 32 levels); omitted values require fixtures."
        )
        return placeholder("value_bound")

    def visit(item: Any) -> Any:
        return _expand_unpack(item, unresolved, _budget=_budget, _depth=_depth + 1)

    if isinstance(value, list):
        return [visit(item) for item in value]
    if not isinstance(value, dict):
        return value
    if TAG in value:
        return value
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key in {"__dynamic_unpack__", "__dynamic_kwargs__"}:
            if isinstance(raw(item), dict) and TAG not in raw(item):
                expanded = visit(raw(item))
                if isinstance(expanded, dict):
                    result.update(expanded)
                else:
                    result[key] = expanded
            else:
                unresolved.append(
                    "Dynamic request options need an explicit recipe binding ("
                    + (str(item.get(TAG, "mapping")) if isinstance(item, dict) else "runtime value")
                    + "). Inspect the request inputs and source references."
                )
                result[key] = item
        else:
            result[key] = visit(item)
    return result


def _build_routes(
    parsed: dict[str, dict[str, Any]],
    on_progress: Callable[[str], None] | None = None,
    config_summaries=None,
) -> list[Route]:
    functions = {
        item["file"] + ":" + item["symbol"]: item
        for data in parsed.values()
        for item in data["functions"]
    }
    module_files = {_module(file): file for file in parsed}
    qualified_functions = {
        _module(item["file"]) + "." + item["symbol"]: key for key, item in functions.items()
    }
    classes = {
        _module(file) + "." + name: {**spec, "file": file, "name": name}
        for file, data in parsed.items()
        for name, spec in data.get("classes", {}).items()
    }

    def absolute(file: str, full: str) -> str:
        if full.startswith(".") and not full.startswith(("./", "../")):
            dots = len(full) - len(full.lstrip("."))
            base = _module(file).split(".") + (
                ["__init__"] if Path(file).stem == "__init__" else []
            )
            return ".".join(base[:-dots] + [full.lstrip(".")])
        return full

    def qualified(file: str, name: str, local_imports: dict[str, str] | None = None) -> str:
        first, _, tail = name.partition(".")
        imported = (local_imports or {}).get(first) or parsed[file].get("imports", {}).get(first)
        return (
            absolute(file, imported + ("." + tail if tail else ""))
            if imported
            else _module(file) + "." + name
        )

    def follow_import(full: str) -> str:
        seen = set()
        while full not in seen:
            seen.add(full)
            module, _, name = full.rpartition(".")
            file = module_files.get(module)
            imported = parsed[file].get("imports", {}).get(name) if file else None
            if not imported:
                break
            full = absolute(file, imported)
        return full

    @lru_cache(maxsize=None)
    def resolve(key: str, callee: str) -> str | None:
        function = functions[key]
        file = function["file"]
        direct = file + ":" + callee
        if direct in functions:
            return direct
        owner = function["symbol"]
        while owner:
            candidate = file + ":" + owner + "." + callee
            if candidate in functions:
                return candidate
            owner = owner.rsplit(".", 1)[0] if "." in owner else ""
        if callee.startswith(("self.", "cls.", "this.")):
            owner = function["symbol"].rsplit(".", 1)[0]
            candidate = file + ":" + owner + "." + callee.split(".", 1)[1]
            if candidate in functions:
                return candidate
        first, _, tail = callee.partition(".")
        imported = function.get("imports", {}).get(first) or parsed[file].get("imports", {}).get(
            first
        )
        if imported:
            full = imported + ("." + tail if tail else "")
            if full.startswith("./") or full.startswith("../"):
                module_path, _, symbol = full.rpartition(".")
                target = (Path(file).parent / module_path).as_posix()
                normalized = os.path.normpath(target)
                for ext in [".ts", ".tsx", ".js", ".jsx", ""]:
                    candidate = normalized + ext + ":" + symbol
                    if candidate in functions:
                        return candidate
            return qualified_functions.get(follow_import(absolute(file, full)))
        return None

    def referenced_bindings(value: Any) -> tuple[str, ...]:
        names = set()
        pending = [value]
        seen = set()
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                names.update(
                    token[6:].split(".")[0]
                    for token in TOKEN.findall(item)
                    if token.startswith("input.")
                )
            elif isinstance(item, (dict, list)) and id(item) not in seen:
                seen.add(id(item))
                pending.extend(item.values() if isinstance(item, dict) else item)
        return tuple(sorted(names))

    @lru_cache(maxsize=None)
    def imported_constants(file: str, wanted: tuple[str, ...]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if config_summaries and file.endswith(".py"):
            for name in config_summaries.computed_names(file):
                if name not in wanted:
                    continue
                summary = config_summaries.resolve(file, name)
                if summary is None:
                    summary = config_summaries.candidates(file, name)
                if summary is not None:
                    result[name] = summary
                elif name in config_summaries.invalid_globals[file]:
                    result[name] = operation(
                        "unknown",
                        reason="Computed configuration may be mutated; its initializer is not an effective runtime value.",
                        source={"file": file, "line": 1, "symbol": name},
                    )
        for alias, imported in parsed[file].get("imports", {}).items():
            if alias not in wanted:
                continue
            if (
                config_summaries
                and file.endswith(".py")
                and not config_summaries.immutable(file, alias)
            ):
                result[alias] = config_summaries.candidates(file, alias) or operation(
                    "unknown",
                    reason="Imported configuration may be mutated; its initializer is not an effective runtime value.",
                    source={"file": file, "line": 1, "symbol": alias},
                )
                continue
            full = absolute(file, imported)
            module, _, name = full.rpartition(".")
            target_file = module_files.get(module)
            if (
                target_file
                and config_summaries
                and name not in parsed[target_file].get("globals", {})
            ):
                summary = config_summaries.resolve(target_file, name)
                if summary is not None:
                    result[alias] = summary
                    continue
            if target_file and name in parsed[target_file].get("globals", {}):
                result[alias] = sourced(
                    parsed[target_file]["globals"][name],
                    {
                        "file": target_file,
                        "line": parsed[target_file].get("global_lines", {}).get(name, 1),
                        "symbol": name,
                    },
                )
            elif full in module_files:
                target_file = module_files[full]
                result[alias] = {
                    name: sourced(
                        value,
                        {
                            "file": target_file,
                            "line": parsed[target_file].get("global_lines", {}).get(name, 1),
                            "symbol": name,
                        },
                    )
                    for name, value in parsed[target_file].get("globals", {}).items()
                }
        return result

    @lru_cache(maxsize=None)
    def function_constants(key: str) -> dict[str, Any]:
        function = functions[key]
        return imported_constants(function["file"], referenced_bindings(function))

    targets: dict[tuple[str, str], str | None] = {}
    parameter_types: dict[str, dict[str, set[str]]] = {}
    parameter_callbacks: dict[str, set[str]] = {}
    parameter_functions: dict[str, dict[str, set[str]]] = {}
    callback_targets: dict[tuple[str, str], set[str]] = {}
    return_types: dict[str, set[str]] = {}
    constructors: dict[tuple[str, str], str] = {}
    for key, function in functions.items():
        for event in function["calls"]:
            candidate = follow_import(
                qualified(function["file"], event["callee"], function.get("imports"))
            )
            if candidate in classes:
                constructors[(key, event["id"])] = candidate

    def types(value: Any, key: str, output_types: dict[str, set[str]]) -> set[str]:
        if isinstance(value, dict):
            if value.get(TAG) == "replace":
                return types(value["value"], key, output_types)
            if value.get(TAG) == "get":
                container = value["container"]
                index = value["key"]
                if (
                    isinstance(container, list)
                    and str(index).isdigit()
                    and int(index) < len(container)
                ):
                    return types(container[int(index)], key, output_types)
                if isinstance(container, str) and str(index).isdigit():
                    match = TOKEN.fullmatch(container)
                    if match and match[1].startswith("steps."):
                        event_id = match[1].split(".")[1]
                        child_key = targets.get((key, event_id))
                        if child_key and isinstance(functions[child_key].get("return"), list):
                            result = functions[child_key]["return"]
                            if int(index) < len(result):
                                return types(result[int(index)], child_key, {})
        if isinstance(value, str):
            match = TOKEN.fullmatch(value)
            if match:
                parts = match[1].split(".")
                if parts[0] == "input":
                    return parameter_types.get(key, {}).get(".".join(parts[1:]), set())
                return output_types.get(parts[1], set())
        return set()

    # Propagate only evidenced constructor types through explicit arguments and returns.
    # Multiple receiver types remain ambiguous, rather than picking a method by its name.
    for _ in range(8):
        if on_progress:
            on_progress(f"Resolving explicit graph edges · pass {_ + 1}/8")
        changed = False
        for key, function in functions.items():
            output_types: dict[str, set[str]] = {}
            for event in function["calls"]:
                event_key = (key, event["id"])
                if event_key in constructors:
                    output_types[event["id"]] = {constructors[event_key]}
                target = resolve(key, event["callee"])
                candidates = parameter_functions.get(key, {}).get(event["callee"], set())
                if candidates:
                    callback_targets[event_key] = candidates.copy()
                    if len(candidates) == 1:
                        target = next(iter(candidates))
                if event["callee"] in parameter_callbacks.get(key, set()):
                    event["potential_sink"] = True
                receiver_types = types(event.get("receiver"), key, output_types)
                if not target and len(receiver_types) == 1:
                    target = qualified_functions.get(
                        next(iter(receiver_types)) + "." + event["callee"].rsplit(".", 1)[-1]
                    )
                if targets.get(event_key) != target:
                    targets[event_key] = target
                    changed = True
                if target:
                    child = functions[target]
                    pairs = list(
                        zip(
                            child["params"][1:]
                            if child["params"][:1] == ["self"]
                            else child["params"],
                            event["args"],
                        )
                    ) + list(event["kwargs"].items())
                    updates = {name: types(value, key, output_types) for name, value in pairs}
                    if receiver_types and child["params"][:1] == ["self"]:
                        updates["self"] = receiver_types
                    for name, values in updates.items():
                        slot = parameter_types.setdefault(target, {}).setdefault(name, set())
                        if not values <= slot:
                            slot.update(values)
                            changed = True
                    for name, value in pairs:
                        function_refs = (
                            {value["target"]}
                            if isinstance(value, dict) and value.get(TAG) == "function"
                            else set()
                        )
                        if isinstance(value, str):
                            for param, refs in parameter_functions.get(key, {}).items():
                                if value == placeholder(param):
                                    function_refs.update(refs)
                        if function_refs:
                            slot = parameter_functions.setdefault(target, {}).setdefault(
                                name, set()
                            )
                            if not function_refs <= slot:
                                slot.update(function_refs)
                                changed = True
                        is_callback = isinstance(value, dict) and value.get(TAG) == "callable"
                        is_forwarded = isinstance(value, str) and any(
                            value == placeholder(param)
                            for param in parameter_callbacks.get(key, set())
                        )
                        if is_callback or is_forwarded:
                            slot = parameter_callbacks.setdefault(target, set())
                            if name not in slot:
                                slot.add(name)
                                changed = True
                    output_types[event["id"]] = return_types.get(target, set())
            values = types(function.get("return"), key, output_types)
            slot = return_types.setdefault(key, set())
            if not values <= slot:
                slot.update(values)
                changed = True
        if not changed:
            break
    parents: dict[str, set[str]] = {}
    reaches: set[str] = set()
    for key, function in functions.items():
        for event in function["calls"]:
            target = targets.get((key, event["id"]))
            for child_target in ({target} if target else set()) | callback_targets.get(
                (key, event["id"]), set()
            ):
                parents.setdefault(child_target, set()).add(key)
            # Imported endpoint constants can establish an HTTP boundary.
            if not event.get("sink"):
                from airoute._source import sink_kind

                url = event.get("url", "")
                callee = event["callee"].lower()
                if is_dynamic(url) and (
                    callee.endswith((".post", ".stream")) or callee in {"fetch", "axios"}
                ):
                    url = substitute(
                        url, imported_constants(function["file"], referenced_bindings(url))
                    )
                event["sink"] = sink_kind(
                    event["callee"], event.get("request", {}), str(materialize(url))
                )
            if event.get("sink") or event.get("potential_sink"):
                reaches.add(key)
    pending = deque(sorted(reaches))
    while pending:
        for parent in sorted(parents.get(pending.popleft(), ())):
            if parent not in reaches:
                reaches.add(parent)
                pending.append(parent)
    reachable = sorted(reaches)
    roots = [
        key
        for key in reachable
        if not any(
            source_scope(functions[parent]["file"]) == source_scope(functions[key]["file"])
            for parent in parents.get(key, ())
        )
        or functions[key].get("decorators")
    ]
    demanded: dict[str, set[str]] = {}

    def references(value: Any) -> set[str]:
        # Only strings contain references. Unused numeric data need not be JSON-encodable.
        found = set()
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                found.update(
                    token.split(".")[1]
                    for token in TOKEN.findall(item)
                    if token.startswith("steps.")
                )
            elif isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        return found

    for key, function in functions.items():
        events = {event["id"]: event for event in function["calls"]}
        needed = {
            event["id"]
            for event in events.values()
            if event.get("sink")
            or event.get("potential_sink")
            or targets.get((key, event["id"])) in reaches
            or bool(callback_targets.get((key, event["id"]), set()) & reaches)
        }
        pending_refs = list(needed | references(function.get("return")))
        while pending_refs:
            event_id = pending_refs.pop()
            if event_id in needed and event_id not in events:
                continue
            event = events.get(event_id)
            if event is None:
                continue
            needed.add(event_id)
            pending_refs.extend(
                references(
                    [event["args"], event["kwargs"], event.get("receiver"), event.get("request")]
                )
                - needed
            )
        demanded[key] = needed
    # Keep disconnected cycles and provider boundaries visible too.
    covered: set[str] = set()

    def cover(start: str) -> None:
        pending = [start]
        while pending:
            key = pending.pop()
            if key in covered:
                continue
            covered.add(key)
            pending.extend(
                targets[(key, event["id"])]
                for event in functions[key]["calls"]
                if targets.get((key, event["id"])) in reaches
            )

    for key in roots:
        cover(key)
    for key in reachable:
        if key not in covered:
            roots.append(key)
            cover(key)
    routes: list[Route] = []
    children: dict[str, set[str]] = {}
    for child, parent_keys in parents.items():
        for parent in parent_keys:
            children.setdefault(parent, set()).add(child)
    sink_functions = {
        key for key, fn in functions.items() if any(event.get("sink") for event in fn["calls"])
    }
    for root_key in roots:
        if on_progress:
            on_progress(f"Tracing possible routes · {len(routes) + 1}/{len(roots)}")
        entry = functions[root_key]
        route_id = (
            re.sub(r"[^a-z0-9]+", "-", entry["symbol"].lower()).strip("-")
            + "-"
            + stable_id(root_key, prefix="")[1:7]
        )
        calls: list[CallSite] = []
        edges: list[RouteEdge] = []
        unresolved: list[str] = []
        expansions = 0
        focus_path: list[str] = []

        def expand(
            key: str,
            bindings: dict[str, Any],
            chain: list[str],
            context: str,
            conditions: list[str],
            loop_depth: int,
            value_depth: int = 0,
        ) -> Any:
            nonlocal expansions
            function = functions[key]
            expansions += 1
            if expansions > MAX_ROUTE_EXPANSIONS or len(calls) >= MAX_ROUTE_CALLS:
                unresolved.append(
                    f"Graph expansion bound reached ({MAX_ROUTE_EXPANSIONS} wrappers / {MAX_ROUTE_CALLS} calls per route); remaining paths are unknown."
                )
                return placeholder("bounded_graph_output")
            if key in chain or len(chain) >= 20:
                unresolved.append(
                    "Recursive or deep wrapper path requires a bounded recipe: " + key
                )
                return placeholder("recursive_output")
            chain = chain + [key]
            bindings = {**function_constants(key), **bindings}
            outputs: dict[str, Any] = {}
            externals: dict[str, str] = {}
            active_events = demanded[key]
            if focus_path:
                # Keep value-producing helpers even when they also contain AI
                # paths. Only the chosen spine contributes provider calls.
                event_map = {event["id"]: event for event in function["calls"]}
                active_events = {
                    event["id"]
                    for event in function["calls"]
                    if (key, targets.get((key, event["id"])))
                    in set(zip(focus_path, focus_path[1:]))
                    or key == focus_path[-1]
                    and event.get("sink")
                }
                pending_refs = list(active_events | references(function.get("return")))
                while pending_refs:
                    event_id = pending_refs.pop()
                    event = event_map.get(event_id)
                    if event is None:
                        continue
                    active_events.add(event_id)
                    pending_refs.extend(
                        references([event["args"], event["kwargs"], event.get("receiver")])
                        - active_events
                    )
                if value_depth >= 3:
                    active_events = set()
                    unresolved.append(
                        "Focused value-helper depth reached (3); return structure and input influence only: "
                        + key
                    )
            for event in function["calls"]:
                if event["id"] not in active_events:
                    continue
                if len(calls) >= MAX_ROUTE_CALLS:
                    unresolved.append(
                        f"Graph call bound reached ({MAX_ROUTE_CALLS} calls per route); remaining paths are unknown."
                    )
                    break
                target = targets.get((key, event["id"]))
                kwargs = _expand_unpack(
                    {
                        name: substitute(value, bindings, outputs)
                        for name, value in event["kwargs"].items()
                    },
                    unresolved,
                )
                args = [substitute(value, bindings, outputs) for value in event["args"]]
                inherited_conditions = conditions + event.get("conditions", [])
                inherited_loop = loop_depth + event.get("loop_depth", 0)
                callback = bindings.get(event["callee"])
                if event["callee"] in function["params"] or event[
                    "callee"
                ] in parameter_functions.get(key, {}):
                    # Global points-to candidates establish inventory reachability,
                    # never the binding used by this particular invocation.
                    target = None
                closure = (
                    callback
                    if isinstance(callback, dict) and callback.get(TAG) == "function"
                    else None
                )
                if closure:
                    target = closure["target"]
                callback = (
                    callback
                    if isinstance(callback, dict) and callback.get(TAG) == "callable"
                    else None
                )
                sink = event.get("sink") or (callback.get("sink") if callback else None)
                if sink:
                    if focus_path and key != focus_path[-1]:
                        continue
                    symbolic_request = request_mapping(
                        _expand_unpack(
                            kwargs if callback else substitute(event["request"], bindings, outputs),
                            unresolved,
                        )
                    )
                    source_ref = SourceRef(
                        file=function["file"],
                        line=event["line"],
                        end_line=event["end_line"],
                        symbol=function["symbol"],
                    )
                    if callback:
                        source_ref = SourceRef.model_validate(callback["source"])
                    inputs = [
                        describe(field, value, source_ref)
                        for field, value in symbolic_request.items()
                        if not field.startswith("__") and field not in {"headers", "api_key"}
                    ]
                    request = request_mapping(materialize(symbolic_request))
                    serialized = json.dumps(request, ensure_ascii=False)
                    event_unresolved = []
                    for item in inputs:
                        if is_dynamic(request.get(item.field)) and contains_operation(
                            symbolic_request.get(item.field)
                        ):
                            event_unresolved.append(
                                f"Request field {item.field} has runtime or alternative values; supply an explicit baseline fixture before replay."
                            )
                    if "value_bound" in serialized or "runtime_bound" in serialized:
                        event_unresolved.append(
                            "Symbolic value bound reached; effective request values are unknown and need explicit fixtures."
                        )
                    if UNICODE_KEY_COLLISION in serialized:
                        event_unresolved.append(
                            "Unicode key collision after lossy surrogate escaping; "
                            "review the source and bind the affected value before replay."
                        )

                    def has_unicode_issue(value):
                        if isinstance(value, dict):
                            return bool(
                                value.get(TAG) == "source" and value.get("unicode_issue")
                            ) or any(has_unicode_issue(child) for child in value.values())
                        return isinstance(value, list) and any(
                            has_unicode_issue(child) for child in value
                        )

                    if has_unicode_issue(symbolic_request):
                        event_unresolved.append(
                            "Computed configuration Unicode was normalized; review escaped units and keys before replay."
                        )
                    if "__dynamic_payload__" in request:
                        event_unresolved.append(
                            "HTTP request payload is assembled dynamically; bind its complete body before replay."
                        )
                    if sink[0] == "other":
                        event_unresolved.append(
                            "A request to a known AI service was discovered, but its endpoint and modality are unresolved; select an explicit adapter before replay."
                        )
                    for token, explanation in externals.items():
                        if token in serialized:
                            event_unresolved.append(explanation)
                    model_value = request.get("model")
                    model = (
                        model_value
                        if isinstance(model_value, str)
                        and not is_dynamic(model_value)
                        and "[REDACTED" not in model_value
                        else None
                    )
                    if model is None:
                        event_unresolved.append(
                            "Model selection is dynamic or implicit; set the baseline model in the recipe."
                        )
                    call_id = stable_id(root_key, context, event["id"])
                    dependency_ids = sorted(
                        {
                            m.split(".")[1]
                            for m in TOKEN.findall(serialized)
                            if m.startswith("steps.")
                        }
                    )
                    parameters = {
                        k: v
                        for k, v in request.items()
                        if k
                        not in {
                            "messages",
                            "input",
                            "contents",
                            "prompt",
                            "system",
                            "instructions",
                            "model",
                            "headers",
                            "api_key",
                        }
                    }
                    call = CallSite(
                        id=call_id,
                        source=source_ref,
                        callee=callback["callee"] if callback else event["callee"],
                        kind=sink[0],
                        provider=sink[1],
                        model=model,
                        model_expression=str(model_value) if model is None else None,
                        parameters=parameters,
                        request=redact(request),
                        prompts=prompt_parts(request, source_ref),
                        context_sources=event.get("context_sources", []),
                        unresolved=event_unresolved,
                        conditions=inherited_conditions,
                        loop_depth=inherited_loop,
                        callers=[functions[k]["symbol"] for k in chain[:-1]],
                        depends_on=dependency_ids,
                        inputs=inputs,
                        resolution="influence"
                        if contains_operation(symbolic_request, "influence")
                        else "reconstructed",
                    )
                    calls.append(call)
                    if focus_path:
                        call.resolution = "influence"
                        call.reachability = "may_reach"
                        call.unresolved.append(
                            "A focused static may-reach path supplies influence evidence, not a reconstructed executable request."
                        )
                        for item in call.inputs:
                            item.sources.extend(
                                SourceRef(
                                    file=functions[node]["file"],
                                    line=functions[node]["line"],
                                    symbol=functions[node]["symbol"],
                                )
                                for node in focus_path
                                if not any(
                                    ref.file == functions[node]["file"]
                                    and ref.line == functions[node]["line"]
                                    for ref in item.sources
                                )
                            )
                            item.evidence.append(
                                "Connected through an explicit static may-reach call/callback path; runtime branches and effective values remain unverified."
                            )
                    parent = chain[-1]
                    edges.append(RouteEdge(source=parent, target=call_id, label="AI request"))
                    for dependency in dependency_ids:
                        edges.append(
                            RouteEdge(source=dependency, target=call_id, label="response → input")
                        )
                    outputs[event["id"]] = "{{steps." + call_id + ".output}}"
                    unresolved.extend(event_unresolved)
                elif (key, event["id"]) in constructors:
                    class_name = constructors[(key, event["id"])]
                    spec = classes[class_name]
                    fields = dict(spec["fields"])
                    init_key = qualified_functions.get(class_name + ".__init__")
                    names = functions[init_key]["params"][1:] if init_key else spec["params"]
                    fields.update(dict(zip(names, args)))
                    fields.update(kwargs)
                    if init_key:
                        init = functions[init_key]
                        init_bindings = {**init.get("defaults", {}), **fields}
                        for name, value in init.get("assignments", {}).items():
                            fields[name.removeprefix("self.")] = substitute(value, init_bindings)
                    outputs[event["id"]] = {"__airoute_class__": class_name, **fields}
                elif target:
                    child = functions[target]
                    child_bindings = dict(child.get("defaults", {}))
                    child_bindings.update(dict(zip(child["params"], args)))
                    child_bindings.update(kwargs)
                    if child["params"][:1] == ["self"]:
                        receiver = substitute(event.get("receiver"), bindings, outputs)
                        child_bindings = {
                            **child.get("defaults", {}),
                            **dict(zip(child["params"][1:], args)),
                            **kwargs,
                            "self": receiver,
                        }
                    if target.startswith(key + "."):
                        child_bindings = {**bindings, **child_bindings}
                    if closure:
                        child_bindings = {**closure.get("captures", {}), **child_bindings}
                    if child.get("var_keyword"):
                        child_bindings[child["var_keyword"]] = {
                            k: v for k, v in kwargs.items() if k not in child["params"]
                        }
                    edges.append(RouteEdge(source=key, target=target, label="calls"))
                    if focus_path:

                        def record_bindings(values, prefix="", depth=0):
                            for name, value in values.items():
                                path = prefix + name
                                tracked = influence([value], {})
                                edges[-1].input_keys[path] = (
                                    sorted({str(item["key"]) for item in tracked["dependencies"]})
                                    if tracked
                                    else []
                                )
                                edges[-1].value_kinds[path] = (
                                    value.get(
                                        TAG, "object" if "__airoute_class__" in value else "mapping"
                                    )
                                    if isinstance(value, dict)
                                    else "symbolic"
                                    if is_dynamic(value)
                                    else "literal"
                                )
                                if isinstance(value, dict) and TAG not in value and depth < 2:
                                    record_bindings(value, path + ".", depth + 1)

                        record_bindings(child_bindings)
                    returned = expand(
                        target,
                        child_bindings,
                        chain,
                        context + "/" + event["id"],
                        inherited_conditions,
                        inherited_loop,
                        0 if target in focus_path else value_depth + 1,
                    )
                    if returned is not None:
                        outputs[event["id"]] = returned
                    else:
                        token = placeholder("wrapper_result_" + event["id"])
                        outputs[event["id"]] = token
                        externals[token] = (
                            f"Return value from {child['symbol']} needs an explicit binding; multiple returns or unsupported helper logic may apply."
                        )
                else:
                    name = event["callee"].rsplit(".", 1)[-1]
                    token = placeholder(name + "_" + str(event["line"]))
                    outputs[event["id"]] = token
                    externals[token] = (
                        f"Fixture needed for {event['callee']}() at {function['file']}:{event['line']}; external code was not executed."
                    )
            unresolved.extend(function.get("notes", []))
            returned = substitute(function.get("return"), bindings, outputs)
            if is_dynamic(returned) and not (
                isinstance(returned, str)
                and returned.startswith("{{steps.call_")
                or isinstance(returned, list)
                or isinstance(returned, dict)
                and TAG not in returned
            ):
                tracked = influence(
                    [bindings.get(name) for name in function.get("return_dependencies", [])],
                    {
                        "file": function["file"],
                        "line": function["line"],
                        "symbol": function["symbol"],
                    },
                )
                if tracked and influence([returned], {}) is None:
                    returned = tracked
            return returned

        expand(root_key, dict(entry.get("defaults", {})), [], root_key, [], 0)
        if source_scope(entry["file"]) == "production" and entry.get("decorators"):
            # Recover one bounded evidence path per missing physical site. This
            # separates may-reach influence from full request reconstruction.
            paths = {root_key: [root_key]}
            pending = deque([root_key])
            while pending:
                node = pending.popleft()
                for child in sorted(children.get(node, ())):
                    if child not in paths:
                        paths[child] = paths[node] + [child]
                        pending.append(child)
            recovered = 0
            for sink_key in sorted(sink_functions & paths.keys()):
                fn = functions[sink_key]
                if any(
                    call.source.file == fn["file"] and call.source.symbol == fn["symbol"]
                    for call in calls
                ):
                    continue
                if recovered >= 8:
                    unresolved.append(
                        "Focused influence bound reached: at most 8 missing sink functions per production entrypoint."
                    )
                    break
                recovered += 1
                focus_path = paths[sink_key]
                expansions = 0
                expand(
                    root_key,
                    dict(entry.get("defaults", {})),
                    [],
                    root_key + "/influence/" + sink_key,
                    [],
                    0,
                )
            focus_path = []
        if not calls:
            continue
        # Multiple possible branches are represented rather than guessed or silently flattened.
        if any(call.conditions for call in calls):
            unresolved.append(
                "Conditional/loop paths are mapped as possible calls; encode branch conditions and bounded repetitions in the recipe before execution."
            )
        route = Route(
            id=route_id,
            name=entry["label"],
            entrypoint=SourceRef(
                file=entry["file"],
                line=entry["line"],
                end_line=entry["end_line"],
                symbol=entry["symbol"],
            ),
            calls=calls,
            edges=edges,
            unresolved=list(dict.fromkeys(unresolved)),
            confidence="medium" if unresolved else "high",
            scope=source_scope(entry["file"]),
        )
        from airoute.rules import audit_route

        route.findings = audit_route(route)
        routes.append(route)
    represented = {
        (call.source.file, call.source.line, call.callee)
        for route in routes
        for call in route.calls
    }
    for key, function in functions.items():
        for event in function["calls"]:
            identity = (function["file"], event["line"], event["callee"])
            if not event.get("sink") or identity in represented:
                continue
            # A graph bound must not erase a provider boundary from the inventory.
            ref = SourceRef(
                file=function["file"],
                line=event["line"],
                end_line=event["end_line"],
                symbol=function["symbol"],
            )
            gaps = [
                "Boundary only: a complete entrypoint path was not recovered. Review graph bounds and dispatch before replay."
            ]
            symbolic = request_mapping(
                _expand_unpack(substitute(event["request"], function_constants(key)), gaps)
            )
            request = request_mapping(materialize(symbolic))
            model = request.get("model")
            model = model if isinstance(model, str) and not is_dynamic(model) else None
            call = CallSite(
                id=stable_id(key, event["id"]),
                source=ref,
                callee=event["callee"],
                kind=event["sink"][0],
                provider=event["sink"][1],
                model=model,
                request=redact(request),
                parameters={
                    name: value
                    for name, value in request.items()
                    if name
                    not in {
                        "model",
                        "messages",
                        "input",
                        "prompt",
                        "contents",
                        "system",
                        "instructions",
                        "headers",
                        "api_key",
                    }
                },
                prompts=prompt_parts(request, ref),
                inputs=[
                    describe(name, value, ref)
                    for name, value in symbolic.items()
                    if not name.startswith("__") and name not in {"headers", "api_key"}
                ],
                unresolved=gaps,
                conditions=event.get("conditions", []),
                loop_depth=event.get("loop_depth", 0),
            )
            route = Route(
                id=stable_id(key, event["id"], prefix="boundary"),
                name=function["label"] + " [boundary only]",
                entrypoint=ref,
                calls=[call],
                unresolved=gaps,
                confidence="low",
                scope=source_scope(function["file"]),
            )
            route.findings = audit_route(route)
            routes.append(route)
            represented.add(identity)
    return sorted(routes, key=lambda route: (route.entrypoint.file, route.entrypoint.line))


def scan_project(
    path: Path | str,
    *,
    use_cache: bool = True,
    state_dir: Path | str | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ScanResult:
    """Read supported source files, trace AI routes, and apply evidence-backed rules.

    Writes only the optional .airoute/cache.json analysis cache. Does not import,
    install, execute, or contact services from the audited project.
    """
    started = perf_counter()
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Project directory does not exist: {root}")
    files, skipped = _source_files(root)
    warnings: list[str] = []
    from airoute.storage import ProjectStore

    store = ProjectStore(root, state_dir) if state_dir is not None else None
    cache_path = (store._directory() if store else root / ".airoute") / "cache.json"
    if store and cache_path.is_symlink():
        raise ValueError("Refusing a symlinked analysis cache.")
    cache: dict[str, Any] = {}
    cache_allowed = use_cache and not cache_path.parent.is_symlink() and not cache_path.is_symlink()
    if cache_allowed:
        try:
            loaded = json.loads(cache_path.read_text())
            if loaded.get("version") == CACHE_VERSION and loaded.get("root") == str(root):
                cache = loaded.get("files", {})
        except (OSError, ValueError, TypeError):
            pass
    parsed: dict[str, dict[str, Any]] = {}
    python_sources: dict[str, str] = {}
    fresh_cache: dict[str, Any] = {}
    cached_count = 0
    language_counts: dict[str, int] = {}
    hashes: list[str] = []
    for index, source_path in enumerate(files):
        if on_progress and index % 100 == 0:
            on_progress(f"Reading source · {index}/{len(files)} files")
        relative = source_path.relative_to(root).as_posix()
        try:
            data = source_path.read_bytes()
            if source_path.suffix == ".py":
                python_sources[relative] = data.decode("utf-8-sig")
            digest = hashlib.sha256(data).hexdigest()
            hashes.append(relative + ":" + digest)
            cached = cache.get(relative)
            valid = isinstance(cached, dict) and cached.get("hash") == digest
            if valid:
                for dependency, expected in cached.get("data", {}).get("dependencies", {}).items():
                    asset = root / dependency
                    if (
                        not asset.resolve().is_relative_to(root)
                        or asset.is_symlink()
                        or any(
                            parent.is_symlink()
                            for parent in asset.parents
                            if parent.is_relative_to(root)
                        )
                        or not asset.is_file()
                        or asset.stat().st_size > MAX_SOURCE_SIZE
                        or hashlib.sha256(asset.read_bytes()).hexdigest() != expected
                    ):
                        valid = False
                        break
            if valid:
                result = cached["data"]
                cached_count += 1
            else:
                source = data.decode("utf-8-sig")
                if source_path.suffix == ".py":
                    from airoute._python_scan import parse_python

                    result = parse_python(source_path, root, source)
                else:
                    from airoute._javascript_scan import parse_javascript

                    result = parse_javascript(source_path, root, source)
            # Normalize every parsed field, including JSON values and object keys,
            # before cache writes, route IDs, and Pydantic serialization.
            result, unpaired = normalize_unicode(result)
            if unpaired:
                result.setdefault("parse_warnings", []).append(
                    f"Unpaired surrogate code units in {relative} are shown as literal "
                    r"\uXXXX escapes; reconstructed values need fixture review."
                )
            result = redact(result)
            parsed[relative] = result
            language_counts[result["language"]] = language_counts.get(result["language"], 0) + 1
            fresh_cache[relative] = {"hash": digest, "data": result}
            warnings.extend(result.get("parse_warnings", []))
            hashes.extend(
                key + ":" + value for key, value in result.get("dependencies", {}).items()
            )
        except (
            SyntaxError,
            UnicodeError,
            OSError,
            ValueError,
            TypeError,
            ImportError,
            RecursionError,
        ) as exc:
            warnings.append(
                f"Could not fully parse {relative}: {type(exc).__name__}: {str(exc)[:160]}"
            )
    if cache_allowed:
        try:
            if store:
                store._directory(create=True)
            else:
                cache_path.parent.mkdir(exist_ok=True)
            temp = cache_path.with_suffix(".tmp")
            if temp.is_symlink():
                raise OSError("Refusing a symlinked analysis cache.")
            temp.write_text(
                json.dumps(
                    {"version": CACHE_VERSION, "root": str(root), "files": fresh_cache},
                    ensure_ascii=False,
                )
            )
            os.replace(temp, cache_path)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            warnings.append("Analysis cache could not be written; results are still available.")
    parsed_at = perf_counter()
    from airoute._config import ConfigSummaries

    summaries = ConfigSummaries(
        root, python_sources, {file: data.get("dependencies", {}) for file, data in parsed.items()}
    )
    routes = _build_routes(parsed, on_progress, config_summaries=summaries)
    from airoute._prompt_components import build_components

    components = build_components(parsed, routes)
    warnings.extend(
        f"Prompt component bound reached in {file}; source inventory is partial."
        for file, data in parsed.items() if data.get("prompt_component_bound")
    )
    warnings.extend(dict.fromkeys(summaries.warnings))
    unknowns = sum(len(route.unresolved) for route in routes)
    return ScanResult(
        project_root=str(root),
        files_scanned=len(parsed),
        files_cached=cached_count,
        files_skipped=skipped,
        language_counts=language_counts,
        routes=routes,
        prompt_components=components,
        warnings=warnings,
        coverage={
            "timing_seconds": {
                "parse": round(parsed_at - started, 3),
                "graph": round(perf_counter() - parsed_at, 3),
            },
            "bounds": {
                "wrapper_depth": 20,
                "wrappers_per_route": MAX_ROUTE_EXPANSIONS,
                "calls_per_route": MAX_ROUTE_CALLS,
                "type_passes": 8,
                "symbolic_nodes": 2048,
                "focused_sink_functions_per_entrypoint": 8,
                "focused_value_helper_depth": 3,
            },
            "bounded_routes": sum(route_is_bounded(route) for route in routes),
            "boundary_inventory": {
                scope: len(
                    {
                        (call.source.file, call.source.line, call.callee)
                        for route in routes
                        for call in route.calls
                        if source_scope(call.source.file) == scope
                    }
                )
                for scope in ("production", "test", "development")
            },
            "supported_languages": ["Python", "JavaScript", "TypeScript"],
            "parsed_files": len(parsed),
            "discovered_ai_calls": len(
                {
                    (call.source.file, call.source.line, call.callee)
                    for route in routes
                    for call in route.calls
                }
            ),
            "routes": len(routes),
            "unresolved_items": unknowns,
            "analysis": "AST and bounded interprocedural tracing",
            "limitations": [
                "Dynamic imports, runtime plugins and reflection are not resolved.",
                "Branches and loops are mapped as possibilities; plans require explicit execution conditions.",
                "Framework-specific chains and arbitrary prompt-building code may need fixture bindings.",
            ],
        },
        fingerprint=hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest(),
    )
