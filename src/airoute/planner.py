"""Build editable, explicit experiment recipes without running application code."""

from __future__ import annotations

import copy
import re
from typing import Any

from airoute.models import QualityCheck, Recipe, RecipeStep, Route, ScanResult, TestCase

PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
PAYLOAD_KEYS = {
    "messages",
    "prompt",
    "input",
    "instructions",
    "system",
    "tools",
    "tool_choice",
    "response_format",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "stop",
    "seed",
    "reasoning",
    "reasoning_effort",
    "modalities",
    "image_config",
    "n",
    "size",
    "resolution",
    "aspect_ratio",
    "quality",
    "output_format",
    "background",
    "input_references",
    "images",
    "state",
    "questions",
    "query",
    "documents",
    "top_n",
    "dimensions",
    "encoding_format",
    "frequency_penalty",
    "presence_penalty",
    "parallel_tool_calls",
    "prompt_cache_key",
    "prompt_cache_options",
    "session_id",
    "provider",
}
IGNORED_SOURCE_KEYS = {
    "model",
    "api_key",
    "base_url",
    "headers",
    "timeout",
    "stream",
    "stream_options",
    "max_retries",
}


def template_variables(value: Any) -> set[str]:
    if isinstance(value, str):
        return {match.group(1).strip() for match in PLACEHOLDER.finditer(value)}
    if isinstance(value, dict):
        return set().union(*(template_variables(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(template_variables(v) for v in value)) if value else set()
    return set()


def build_recipe(route: Route, scan: ScanResult | None = None) -> Recipe:
    steps: list[RecipeStep] = []
    unresolved = list(route.unresolved)
    assumptions = [
        "Synthetic inputs are proposed fixtures, not observed production traffic.",
        "Small, typical and large cases use increasing synthetic input sizes; edit them to match real workloads.",
        "Acceptance needs a task-specific oracle. The proposed human check deliberately leaves quality unverified.",
        "Application services and code are never imported or executed by this recipe.",
    ]
    variables: set[str] = set()
    checks: list[QualityCheck] = []
    for call in route.calls:
        if call.resolution == "influence" or call.reachability == "may_reach":
            unresolved.append(
                f"{call.id}: influence-only path; effective request and runtime reachability require explicit fixture review."
            )
        request = copy.deepcopy(call.request)
        if isinstance(request.get("json"), dict):
            request = request["json"]
        if isinstance(request.get("contents"), str) and "messages" not in request:
            request["messages"] = [{"role": "user", "content": request.pop("contents")}]
        dropped = (set(request) | set(call.parameters)) - PAYLOAD_KEYS - IGNORED_SOURCE_KEYS
        if dropped:
            unresolved.append(
                f"{call.id}: source options need explicit translation before replay: {', '.join(sorted(dropped))}."
            )
        request = {key: value for key, value in request.items() if key in PAYLOAD_KEYS}
        for key, value in call.parameters.items():
            if key in PAYLOAD_KEYS and key not in request:
                request[key] = copy.deepcopy(value)
        kind = call.kind if call.kind != "other" else "chat"
        if call.kind == "other":
            unresolved.append(
                f"{call.id}: unsupported request kind; select an endpoint adapter explicitly."
            )
        if kind == "chat" and "messages" not in request and "input" not in request:
            if call.prompts:
                request["messages"] = [
                    {"role": part.role, "content": part.template} for part in call.prompts
                ]
            elif "prompt" in request:
                request["messages"] = [{"role": "user", "content": request.pop("prompt")}]
            else:
                unresolved.append(f"{call.id}: prompt could not be reconstructed.")
                request["messages"] = [{"role": "user", "content": "{{input.prompt}}"}]
        if kind == "chat" and "system" in request:
            system = request.pop("system")
            if isinstance(request.get("messages"), list):
                request["messages"].insert(0, {"role": "system", "content": system})
            else:
                unresolved.append(
                    f"{call.id}: dynamic messages need the system instruction inserted explicitly."
                )
        endpoint = (
            "/responses"
            if kind == "chat" and "input" in request and "messages" not in request
            else None
        )
        if kind == "image" and "prompt" not in request and "messages" not in request:
            request["prompt"] = "{{input.image_prompt}}"
            unresolved.append(f"{call.id}: image prompt must be supplied.")
        if kind == "decision" and not {"state", "questions"}.issubset(request):
            unresolved.append(f"{call.id}: decision state/questions need explicit fixtures.")
        if kind == "embedding" and "input" not in request:
            request["input"] = "{{input.document}}"
            unresolved.append(f"{call.id}: embedding input needs an explicit fixture.")
        if kind == "rerank" and not {"query", "documents"}.issubset(request):
            unresolved.append(f"{call.id}: rerank query/documents need explicit fixtures.")
        if call.loop_depth:
            unresolved.append(
                f"{call.id}: code is inside a loop; specify bounded iterations as explicit recipe steps."
            )
        if call.conditions:
            unresolved.append(
                f"{call.id}: translate code branch conditions to recipe 'when' rules: {'; '.join(call.conditions)}"
            )
        unresolved.extend(f"{call.id}: {item}" for item in call.unresolved)
        for variable in template_variables(request):
            if variable.startswith("input."):
                variables.add(variable.removeprefix("input."))
            elif not variable.startswith("steps."):
                unresolved.append(
                    f"{call.id}: unsupported template binding {variable!r}; use input.* or steps.*.output."
                )
        dependencies = list(call.depends_on)
        dependencies.extend(
            v.split(".")[1]
            for v in template_variables(request)
            if v.startswith("steps.") and len(v.split(".")) >= 3
        )
        retries = call.parameters.get("max_retries", 0)
        if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0 or retries > 5:
            unresolved.append(f"{call.id}: retry count needs an explicit integer from 0 to 5.")
            retries = 0
        steps.append(
            RecipeStep(
                id=call.id,
                kind=kind,
                model=call.model,
                endpoint=endpoint,
                request=request,
                depends_on=list(dict.fromkeys(dependencies)),
                retries=retries,
                source=call.source,
            )
        )
        schema = request.get("response_format", {})
        if isinstance(schema, dict) and schema.get("type") == "json_schema":
            schema = schema.get("json_schema", {}).get("schema")
            if isinstance(schema, dict):
                checks.append(
                    QualityCheck(
                        kind="json_schema",
                        expected=schema,
                        step_id=call.id,
                        description="Output follows the schema required by the source code.",
                    )
                )
    checks.append(
        QualityCheck(
            kind="human",
            description="Replace with expected answers or review the task result before accepting it.",
        )
    )
    cases: list[TestCase] = []
    for case_id, name, paragraphs in [
        ("small", "Small input", 1),
        ("typical", "Typical input", 8),
        ("large", "Large input", 64),
    ]:
        values: dict[str, Any] = {}
        for variable in sorted(variables):
            _assign(values, variable, _fixture(variable, paragraphs))
        cases.append(TestCase(id=case_id, name=name, variables=values, checks=checks))
    return Recipe(
        name=route.name,
        route_id=route.id,
        project_root=scan.project_root if scan else "",
        code_fingerprint=scan.fingerprint if scan else "",
        steps=steps,
        cases=cases,
        assumptions=assumptions,
        unresolved=list(dict.fromkeys(unresolved)),
    )


def _assign(container: dict, path: str, value: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        current = container.get(part)
        if not isinstance(current, dict):
            current = container[part] = {}
        container = current
    container[parts[-1]] = value


def _fixture(name: str, paragraphs: int) -> Any:
    leaf = name.split(".")[-1].lower()
    passage = "The project reduces repeated manual work. Its first release supports document summaries and ticket classification. The team will compare accuracy, response time and total cost using the same examples."
    if any(word in leaf for word in ["history", "messages"]):
        return [{"role": "user", "content": passage} for _ in range(paragraphs)]
    if leaf in {"documents", "chunks", "files", "items"}:
        return [passage for _ in range(paragraphs)]
    if leaf in {"count", "limit", "max_tokens", "top_k", "n"}:
        return min(paragraphs, 5)
    if leaf.startswith(("is_", "has_", "use_", "enable_")):
        return True
    if any(word in leaf for word in ["timestamp", "date", "now"]):
        return "2026-01-01T12:00:00Z"
    if leaf.endswith("_id"):
        return "synthetic-example-001"
    if "image_prompt" in leaf:
        return "A simple geometric illustration of a compass on a plain background."
    if leaf in {"question", "query"}:
        return "What does the first release support?"
    return "\n\n".join(passage for _ in range(paragraphs))
