"""Shared digest, grouping, and short labels for all audit surfaces."""

from __future__ import annotations

import json
from collections import Counter
from airoute._source import route_is_bounded

from airoute.models import CallSite, Finding, RequestInput, Route, ScanResult

SEVERITY = {"high": 0, "medium": 1, "low": 2, "info": 3}


def call_groups(
    route: Route, *, settings_only: bool = False
) -> list[tuple[CallSite, list[CallSite]]]:
    """Share identical input evidence while retaining every path context."""
    groups: dict[str, list[CallSite]] = {}
    for call in route.calls:
        value = call.model_dump(exclude={"id", "conditions", "depends_on", "unresolved"})
        if settings_only:
            payload_fields = {
                "messages",
                "prompt",
                "input",
                "contents",
                "instructions",
                "system",
                "documents",
                "query",
            }
            value.pop("prompts")
            value.pop("request")
            value.pop("context_sources")
            value["parameters"] = {
                name: item for name, item in call.parameters.items() if name not in payload_fields
            }
            for item in value["inputs"]:
                if item["field"] in payload_fields:
                    item.pop("options")
                    item.pop("default")
        key = json.dumps(value, sort_keys=True)
        groups.setdefault(key, []).append(call)
    return [(calls[0], calls) for calls in groups.values()]


def grouped_findings(scan: ScanResult | Route) -> list[Finding]:
    groups: dict[str, Finding] = {}
    for route in [scan] if isinstance(scan, Route) else scan.routes:
        for item in route.findings:
            details = {
                name: value
                for name, value in item.details.items()
                if name not in {"conditions", "loop_depth"}
            }
            key = json.dumps(
                [item.rule_id, item.source.model_dump() if item.source else route.id, details],
                sort_keys=True,
            )
            if key not in groups:
                groups[key] = item.model_copy(deep=True)
                groups[key].details = details
                groups[key].details["affected_routes"] = []
                groups[key].details["finding_instances"] = 0
                if item.rule_id == "workflow.loop":
                    groups[
                        key
                    ].description = "This request can be reached inside loops. Inspect each affected call context for nesting and conditions; execution frequency is unmeasured."
            groups[key].details["finding_instances"] += 1
            affected = groups[key].details["affected_routes"]
            context = next((context for context in affected if context["id"] == route.id), None)
            if context is None:
                context = {
                    "id": route.id,
                    "scope": route.scope,
                    "conditions": [],
                    "call_contexts": [],
                }
                affected.append(context)
            matching = (
                [call for call in route.calls if call.id == item.call_id]
                if item.call_id
                else [
                    call
                    for call in route.calls
                    if call.source == item.source
                    and (
                        "conditions" not in item.details
                        or call.conditions == item.details["conditions"]
                    )
                    and (
                        "loop_depth" not in item.details
                        or call.loop_depth == item.details["loop_depth"]
                    )
                ]
            )
            if not item.call_id and len(matching) != 1:
                matching = []
                context["attribution"] = (
                    "Legacy source-level finding; producing call identity is unavailable."
                )
            for call in matching:
                call_context = {
                    "call_id": call.id,
                    "conditions": call.conditions,
                    "loop_depth": call.loop_depth,
                }
                if call_context not in context["call_contexts"]:
                    context["call_contexts"].append(call_context)
                context["conditions"] = sorted(set(context["conditions"]) | set(call.conditions))
    return sorted(
        groups.values(),
        key=lambda item: (
            item.category == "gap",
            SEVERITY[item.severity],
            item.confidence != "high",
            item.source.file if item.source else "",
            item.rule_id,
        ),
    )


def digest(scan: ScanResult) -> dict:
    findings = grouped_findings(scan)
    inventory = scan.coverage.get("boundary_inventory")
    if inventory is None:
        inventory = {
            scope: len(
                {
                    (call.source.file, call.source.line, call.callee)
                    for route in scan.routes
                    if route.scope == scope
                    for call in route.calls
                }
            )
            for scope in ("production", "test", "development")
        }
    return {
        "boundaries": inventory,
        "routes": dict(Counter(route.scope for route in scan.routes)),
        "issues": sum(item.category != "gap" for item in findings),
        "analysis_gaps": sum(item.category == "gap" for item in findings),
        "request_controlled_calls": sum(
            any(item.origin == "request" for item in call.inputs)
            for route in scan.routes
            for call in route.calls
        ),
        "bounded_routes": sum(route_is_bounded(route) for route in scan.routes),
    }


def input_summary(item: RequestInput) -> str:
    values = {json.dumps(option.value, sort_keys=True) for option in item.options}
    if item.origin == "request":
        selection = (
            f"{len(values)} provider values"
            if item.completeness == "finite"
            else (f"{len(values)} candidates · partial" if values else item.completeness)
        )
        return "request: " + ", ".join(item.input_keys) + " · " + selection
    if (
        item.completeness == "finite"
        and len(values) == 1
        and item.field not in {"messages", "input", "prompt", "contents", "system", "instructions"}
    ):
        value = item.options[0].value
        if isinstance(value, (str, int, float, bool)) or value is None:
            label = str(value)
            return item.origin + ": " + (label if len(label) <= 48 else label[:45] + "…")
    return item.origin + " · " + item.completeness
