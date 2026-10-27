"""Deterministic, incremental discovery and interprocedural AI route tracing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pathspec

from airoute._source import (
    TOKEN,
    UNICODE_KEY_COLLISION,
    is_dynamic,
    normalize_unicode,
    placeholder,
    prompt_parts,
    redact,
    stable_id,
    substitute,
)
from airoute.models import CallSite, Route, RouteEdge, ScanResult, SourceRef

CACHE_VERSION = 9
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


def _source_files(root: Path) -> tuple[list[Path], int]:
    files: list[Path] = []
    skipped = 0
    ignore_specs: list[tuple[Path, Any]] = []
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

        def ignored(candidate: Path, directory_: bool = False) -> bool:
            matched = False
            for base, spec in ignore_specs:
                try:
                    local = candidate.relative_to(base).as_posix() + ("/" if directory_ else "")
                except ValueError:
                    continue
                result = spec.check_file(local)
                if result.include is not None:
                    matched = bool(result.include)
            return matched

        kept = []
        for name in sorted(dirs):
            candidate = folder / name
            if (
                name in IGNORE_DIRS
                or name.startswith(".env")
                or candidate.is_symlink()
                or ignored(candidate, True)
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
                or name.startswith(".env")
                or name in {"secrets.py", "credentials.py"}
                or ignored(candidate)
                or name.endswith(".min.js")
                or name.endswith(".d.ts")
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


def _expand_unpack(value: Any, unresolved: list[str]) -> Any:
    if isinstance(value, list):
        return [_expand_unpack(item, unresolved) for item in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key in {"__dynamic_unpack__", "__dynamic_kwargs__"}:
            if isinstance(item, dict):
                result.update(_expand_unpack(item, unresolved))
            else:
                unresolved.append(
                    "Dynamic request options need an explicit recipe binding: " + str(item)
                )
        else:
            result[key] = _expand_unpack(item, unresolved)
    return result


def _build_routes(parsed: dict[str, dict[str, Any]]) -> list[Route]:
    functions = {
        item["file"] + ":" + item["symbol"]: item
        for data in parsed.values()
        for item in data["functions"]
    }
    module_files = {_module(file): file for file in parsed}

    def resolve(function: dict[str, Any], callee: str) -> str | None:
        file = function["file"]
        direct = file + ":" + callee
        if direct in functions:
            return direct
        if callee.startswith(("self.", "cls.", "this.")):
            owner = function["symbol"].rsplit(".", 1)[0]
            candidate = file + ":" + owner + "." + callee.split(".", 1)[1]
            if candidate in functions:
                return candidate
        first, _, tail = callee.partition(".")
        imported = parsed[file].get("imports", {}).get(first)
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
            elif full.startswith("."):
                dots = len(full) - len(full.lstrip("."))
                base = _module(file).split(".")[:-dots]
                full = ".".join(base + [full.lstrip(".")])
            for module, target_file in module_files.items():
                if full.startswith(module + "."):
                    candidate = target_file + ":" + full[len(module) + 1 :]
                    if candidate in functions:
                        return candidate
        return None

    def imported_constants(function: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for alias, imported in parsed[function["file"]].get("imports", {}).items():
            full = imported
            if full.startswith(".") and not full.startswith(("./", "../")):
                dots = len(full) - len(full.lstrip("."))
                full = ".".join(_module(function["file"]).split(".")[:-dots] + [full.lstrip(".")])
            for module, target_file in module_files.items():
                if full.startswith(module + "."):
                    name = full[len(module) + 1 :]
                    if name in parsed[target_file].get("globals", {}):
                        result[alias] = parsed[target_file]["globals"][name]
        return result

    targets: dict[tuple[str, str], str | None] = {}
    called: set[str] = set()
    for key, function in functions.items():
        for event in function["calls"]:
            target = resolve(function, event["callee"])
            targets[(key, event["id"])] = target
            if target:
                called.add(target)
    reaches: dict[str, bool] = {}

    def has_ai(key: str, stack: set[str] | None = None) -> bool:
        if key in reaches:
            return reaches[key]
        stack = set(stack or ())
        if key in stack:
            return False
        stack.add(key)
        answer = any(
            event.get("sink")
            or (targets.get((key, event["id"])) and has_ai(targets[(key, event["id"])], stack))
            for event in functions[key]["calls"]
        )
        if answer:
            reaches[key] = True
        return bool(answer)

    reachable = [key for key in functions if has_ai(key)]
    roots = [key for key in reachable if key not in called or functions[key].get("decorators")]
    if not roots:
        roots = reachable[:1]
    routes: list[Route] = []
    for root_key in roots:
        entry = functions[root_key]
        route_id = (
            re.sub(r"[^a-z0-9]+", "-", entry["symbol"].lower()).strip("-")
            + "-"
            + stable_id(root_key, prefix="")[1:7]
        )
        calls: list[CallSite] = []
        edges: list[RouteEdge] = []
        unresolved: list[str] = []

        def expand(
            key: str,
            bindings: dict[str, Any],
            chain: list[str],
            context: str,
            conditions: list[str],
            loop_depth: int,
        ) -> Any:
            function = functions[key]
            if key in chain or len(chain) >= 20:
                unresolved.append(
                    "Recursive or deep wrapper path requires a bounded recipe: " + key
                )
                return placeholder("recursive_output")
            chain = chain + [key]
            bindings = {**imported_constants(function), **bindings}
            outputs: dict[str, Any] = {}
            externals: dict[str, str] = {}
            for event in function["calls"]:
                target = targets.get((key, event["id"]))
                kwargs = _expand_unpack(substitute(event["kwargs"], bindings, outputs), unresolved)
                args = substitute(event["args"], bindings, outputs)
                inherited_conditions = conditions + event.get("conditions", [])
                inherited_loop = loop_depth + event.get("loop_depth", 0)
                if event.get("sink"):
                    request = _expand_unpack(
                        substitute(event["request"], bindings, outputs), unresolved
                    )
                    serialized = json.dumps(request, ensure_ascii=False)
                    event_unresolved = []
                    if UNICODE_KEY_COLLISION in serialized:
                        event_unresolved.append(
                            "Unicode key collision after lossy surrogate escaping; "
                            "review the source and bind the affected value before replay."
                        )
                    if "__dynamic_payload__" in request:
                        event_unresolved.append(
                            "HTTP request payload is assembled dynamically; bind its complete body before replay."
                        )
                    if event["sink"][0] == "other":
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
                    source_ref = SourceRef(
                        file=function["file"],
                        line=event["line"],
                        end_line=event["end_line"],
                        symbol=function["symbol"],
                    )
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
                        callee=event["callee"],
                        kind=event["sink"][0],
                        provider=event["sink"][1],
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
                    )
                    calls.append(call)
                    parent = chain[-1]
                    edges.append(RouteEdge(source=parent, target=call_id, label="AI request"))
                    for dependency in dependency_ids:
                        edges.append(
                            RouteEdge(source=dependency, target=call_id, label="response → input")
                        )
                    outputs[event["id"]] = "{{steps." + call_id + ".output}}"
                    unresolved.extend(event_unresolved)
                elif target:
                    child = functions[target]
                    child_bindings = dict(child.get("defaults", {}))
                    child_bindings.update(dict(zip(child["params"], args)))
                    child_bindings.update(kwargs)
                    if child.get("var_keyword"):
                        child_bindings[child["var_keyword"]] = {
                            k: v for k, v in kwargs.items() if k not in child["params"]
                        }
                    edges.append(RouteEdge(source=key, target=target, label="calls"))
                    returned = expand(
                        target,
                        child_bindings,
                        chain,
                        context + "/" + event["id"],
                        inherited_conditions,
                        inherited_loop,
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
            return substitute(function.get("return"), bindings, outputs)

        expand(root_key, dict(entry.get("defaults", {})), [], root_key, [], 0)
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
        )
        from airoute.rules import audit_route

        route.findings = audit_route(route)
        routes.append(route)
    return sorted(routes, key=lambda route: (route.entrypoint.file, route.entrypoint.line))


def scan_project(path: Path | str, *, use_cache: bool = True) -> ScanResult:
    """Read supported source files, trace AI routes, and apply evidence-backed rules.

    Writes only the optional .airoute/cache.json analysis cache. Does not import,
    install, execute, or contact services from the audited project.
    """
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Project directory does not exist: {root}")
    files, skipped = _source_files(root)
    warnings: list[str] = []
    cache_path = root / ".airoute" / "cache.json"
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
    fresh_cache: dict[str, Any] = {}
    cached_count = 0
    language_counts: dict[str, int] = {}
    hashes: list[str] = []
    for source_path in files:
        relative = source_path.relative_to(root).as_posix()
        try:
            data = source_path.read_bytes()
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
        except OSError:
            warnings.append("Analysis cache could not be written; results are still available.")
    routes = _build_routes(parsed)
    unknowns = sum(len(route.unresolved) for route in routes)
    return ScanResult(
        project_root=str(root),
        files_scanned=len(parsed),
        files_cached=cached_count,
        files_skipped=skipped,
        language_counts=language_counts,
        routes=routes,
        warnings=warnings,
        coverage={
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
