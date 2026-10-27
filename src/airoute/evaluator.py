"""Small, deterministic acceptance checks. A missing oracle is never a pass."""

from __future__ import annotations

import json
from itertools import islice
import re

import regex as bounded_regex
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

from airoute.models import CheckResult, QualityCheck


def evaluate(output: Any, checks: list[QualityCheck], step_id: str) -> list[CheckResult]:
    results: list[CheckResult] = []
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
    for check in checks:
        if check.step_id is not None and check.step_id != step_id:
            continue
        passed: bool | None = None
        detail = ""
        try:
            if check.kind == "human":
                detail = "Human acceptance has not been recorded; quality remains unverified."
            elif check.kind == "contains":
                passed = str(check.expected) in text
            elif check.kind == "not_contains":
                passed = str(check.expected) not in text
            elif check.kind == "equals":
                passed = output == check.expected
            elif check.kind == "choice":
                passed = output in check.expected
            elif check.kind == "max_chars":
                passed = len(text) <= int(check.expected)
            elif check.kind == "regex":
                # Deliberately bounded patterns/output; reject high-risk constructs.
                pattern = str(check.expected)
                if len(pattern) > 512 or len(text) > 100_000:
                    raise ValueError(
                        "Regex pattern/output exceeds the bounded acceptance-check size"
                    )
                passed = bounded_regex.search(pattern, text, timeout=0.1) is not None
            elif check.kind == "json_schema":
                if len(text) > 100_000 or len(json.dumps(check.expected)) > 64_000:
                    raise ValueError("JSON Schema or output exceeds the bounded validation size")
                value = json.loads(output) if isinstance(output, str) else output
                if _external_refs(check.expected):
                    raise ValueError("External JSON Schema references are not allowed")
                schema = _bounded_schema(check.expected)
                Draft202012Validator.check_schema(schema)
                errors = list(islice(Draft202012Validator(schema).iter_errors(value), 3))
                passed = not errors
                detail = "; ".join(error.message for error in errors[:3])
        except (
            ValueError,
            TypeError,
            KeyError,
            SchemaError,
            re.error,
            bounded_regex.error,
            TimeoutError,
            RecursionError,
        ) as exc:
            passed = False
            detail = f"Invalid check or output: {exc}"
        results.append(
            CheckResult(
                kind=check.kind, passed=passed, description=check.description, detail=detail
            )
        )
    return results


def _external_refs(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            (key in {"$ref", "$dynamicRef"} and isinstance(item, str) and not item.startswith("#"))
            or _external_refs(item)
            for key, item in value.items()
        )
    return isinstance(value, list) and any(_external_refs(item) for item in value)


def _bounded_schema(schema: Any) -> Any:
    """Expand acyclic local references; avoid regex/recursive evaluator hazards."""
    visited = 0

    def expand(value: Any, depth: int = 0, refs: tuple = ()) -> Any:
        nonlocal visited
        visited += 1
        if depth > 32 or visited > 2000:
            raise ValueError("JSON Schema exceeds bounded nesting/size")
        if isinstance(value, dict):
            if isinstance(value.get("pattern"), str) or "patternProperties" in value:
                raise ValueError(
                    "JSON Schema regex keywords are not supported; use a separate timeout-bounded regex check"
                )
            if "$dynamicRef" in value or "$recursiveRef" in value:
                raise ValueError("Dynamic/recursive JSON Schema references are not supported")
            if "$ref" in value:
                ref = value["$ref"]
                if not isinstance(ref, str) or not ref.startswith("#/") or ref in refs:
                    raise ValueError("Only acyclic local JSON Schema pointers are supported")
                target = schema
                try:
                    for segment in ref[2:].split("/"):
                        target = target[segment.replace("~1", "/").replace("~0", "~")]
                except (KeyError, TypeError):
                    raise ValueError("JSON Schema reference does not resolve locally") from None
                resolved = expand(target, depth + 1, (*refs, ref))
                siblings = {key: item for key, item in value.items() if key != "$ref"}
                return (
                    {"allOf": [resolved, expand(siblings, depth + 1, refs)]}
                    if siblings
                    else resolved
                )
            return {key: expand(item, depth + 1, refs) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item, depth + 1, refs) for item in value]
        return value

    return expand(schema)


def acceptance(results: list[CheckResult]) -> bool | None:
    if not results:
        return None
    if any(result.passed is False for result in results):
        return False
    if any(result.passed is None for result in results):
        return None
    return True
