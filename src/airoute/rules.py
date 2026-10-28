"""Offline efficiency rules. Observations and optimization hypotheses stay distinct."""

from __future__ import annotations

import json
import re
from typing import Any

from airoute._source import TOKEN, stable_id
from airoute.models import CallSite, Finding, Route


def audit_route(route: Route) -> list[Finding]:
    findings: list[Finding] = []

    def add(
        call: CallSite,
        rule: str,
        title: str,
        description: str,
        recommendation: str,
        *,
        severity: str = "medium",
        evidence: str = "code",
        confidence: str = "high",
        details: dict[str, Any] | None = None,
    ) -> None:
        findings.append(
            Finding(
                id=stable_id(route.id, call.id, rule, prefix="finding"),
                rule_id=rule,
                title=title,
                severity=severity,
                evidence=evidence,
                confidence=confidence,
                description=description,
                recommendation=recommendation,
                source=call.source,
                route_id=route.id,
                call_id=call.id,
                details=details or {},
                category="gap"
                if rule in {"model.unresolved", "trace.prompt_unknown"}
                else "hypothesis"
                if evidence == "estimated"
                else "observation",
            )
        )

    for call in route.calls:
        params = call.parameters
        prompts = call.prompts
        all_text = "\n".join(prompt.template for prompt in prompts)
        source = "\n".join(call.context_sources)
        # Context names count only when they are present in the reconstructed payload.
        combined = " ".join(TOKEN.findall(all_text))
        classifier = bool(
            re.search(
                r"classif|label|categor|routing|route_intent|decid",
                route.name + " " + call.source.symbol,
                re.I,
            )
        ) or bool(
            re.search(
                r"(?:exactly one|single) (?:label|category|word)|classify this", all_text, re.I
            )
        )
        if call.kind == "chat":
            cap = params.get(
                "max_completion_tokens", params.get("max_tokens", params.get("max_output_tokens"))
            )
            config = params.get("generation_config", params.get("config", {}))
            if cap is None and isinstance(config, dict):
                cap = config.get("max_output_tokens", config.get("maxOutputTokens"))
            if cap is None and not any(key.startswith("__dynamic_") for key in params):
                add(
                    call,
                    "output.unbounded",
                    "No request-level output limit",
                    "This call supplies no visible output-token limit. A client or provider default may still apply.",
                    "Set a task-appropriate maximum and verify truncation and quality on difficult cases. Count reasoning within the provider's output budget.",
                    details={"scope": "visible request"},
                )
            effort = params.get("reasoning_effort")
            reasoning = params.get("reasoning")
            if isinstance(reasoning, dict):
                effort = reasoning.get("effort", effort)
            if classifier and effort in {"high", "xhigh", "max", "ultra"}:
                add(
                    call,
                    "reasoning.classifier",
                    "High reasoning for a small decision",
                    "A classification or routing task explicitly requests high reasoning effort. Whether that extra work improves accuracy is unmeasured.",
                    "Compare a lower effort and a small decision model using the same labelled cases. Include the cost of any downstream calls triggered by wrong decisions.",
                    evidence="estimated",
                    confidence="medium",
                    details={"effort": effort},
                )
            if classifier and isinstance(cap, (int, float)) and cap > 256:
                add(
                    call,
                    "output.classifier",
                    "Large output allowance for a label",
                    f"The task asks for a short decision but permits {int(cap):,} output tokens. A ceiling is not itself a billed cost.",
                    "Test a smaller output cap with schema or exact-label checks; preserve enough room for reasoning if the selected model needs it.",
                    severity="low",
                    evidence="estimated",
                    confidence="medium",
                    details={"output_cap": cap},
                )

        for prompt in prompts:
            match = TOKEN.search(prompt.template)
            if match and match.start() < 128 and len(prompt.template[match.end() :]) >= 1024:
                add(
                    call,
                    "cache.unstable_prefix",
                    "Changing text precedes reusable context",
                    "A variable appears near the start of a prompt before at least 1,024 characters of otherwise reusable text. This can reduce shared-prefix caching.",
                    "Put stable instructions and tool definitions first, then request-specific values. Measure observed cache reads, writes and net savings with the same provider.",
                    evidence="estimated",
                    confidence="medium",
                    details={
                        "variable": match.group(1),
                        "static_suffix_characters": len(prompt.template[match.end() :]),
                    },
                )
                break
        duplicate = False
        for i, left in enumerate(prompts):
            static_fragments = [
                fragment
                for fragment in TOKEN.split(left.template)[::2]
                if len(fragment.strip()) >= 1000
            ]
            for right in prompts[i + 1 :]:
                for fragment in static_fragments:
                    if fragment in right.template:
                        add(
                            call,
                            "context.duplicate",
                            "Long instructions appear twice",
                            "The same substantial text is included in more than one prompt block in this request.",
                            "Keep one authoritative copy in a stable position. Verify that removing the repeat preserves instruction adherence and output quality.",
                            details={"duplicate_characters": len(fragment)},
                        )
                        duplicate = True
                        break
                if duplicate:
                    break
            if duplicate:
                break
        history = re.search(
            r"\b(history|conversation|chat_history|message_history)\b", combined, re.I
        )
        local_bound = bool(
            re.search(r"\[\s*-?\d+\s*:\s*(?:\d+)?\s*\]|\.(?:slice|take|limit)\s*\(\s*-?\d+", source)
        )
        if history and not local_bound:
            add(
                call,
                "context.history_growth",
                "Conversation context has no visible bound",
                "Conversation history is passed into this request, with no local truncation or selection visible at this call site. Upstream limits may exist.",
                "Add a declared context budget and test short, normal and long conversations. Try a recent-turn window plus selected facts before adding retrieval.",
                evidence="estimated",
                confidence="medium",
                details={"growth_variable": history.group(1), "upstream_limits_verified": False},
            )
        corpus = re.search(
            r"\b(documents|all_documents|corpus|entire document collection|knowledge_base|all_files)\b",
            combined,
            re.I,
        )
        if corpus:
            add(
                call,
                "context.corpus_growth",
                "A growing document collection enters the prompt",
                "The request includes a document collection. Its production size and growth rate cannot be proven from this source alone.",
                "Test realistic corpus sizes. Compare selective loading, deduplication or retrieval against full context, including retrieval cost, recall and answer quality.",
                evidence="estimated",
                confidence="medium",
                details={"growth_variable": corpus.group(1)},
            )
        if call.loop_depth:
            add(
                call,
                "workflow.loop",
                "Model requests multiply inside a loop",
                f"This AI call is nested in {call.loop_depth} loop(s). The route's true cost depends on iteration counts and retries.",
                "Verify iteration and retry bounds and a total route budget. Compare batching or bounded concurrency where the task permits it; include every attempt in cost accounting.",
                severity="high",
                details={"loop_depth": call.loop_depth, "conditions": call.conditions},
            )
        if any(condition.startswith(("except", "catch")) for condition in call.conditions):
            add(
                call,
                "workflow.fallback",
                "Failure path adds another model request",
                "This request occurs in an exception-handling path. Its cost must be included in successful route totals.",
                "Measure failure frequency and all attempts. Retry only transient failures, cap attempts and compare fallback quality.",
                severity="low",
            )
        if call.kind == "image":
            count = params.get("n", params.get("num_images", 1))
            if isinstance(count, (int, float)) and count > 1:
                add(
                    call,
                    "image.variants",
                    "Several images generated per request",
                    f"The request asks for {count} images. Whether all are needed is a product-quality decision.",
                    "Compare fewer candidates or staged generation. Rank by total cost per accepted image, including rejected outputs and retries.",
                    evidence="estimated",
                    confidence="medium",
                    details={"image_count": count},
                )
            size = str(params.get("size", params.get("resolution", "")))
            pixel_match = re.fullmatch(r"(\d+)x(\d+)", size)
            large = (
                pixel_match and int(pixel_match.group(1)) * int(pixel_match.group(2)) > 1_048_576
            ) or size.upper() in {"2K", "4K"}
            if large or params.get("quality") in {"high", "hd"}:
                add(
                    call,
                    "image.quality_budget",
                    "High image detail deserves a comparison",
                    "The request selects high quality or a large output size. Actual provider pricing and acceptable visual quality must be measured.",
                    "Compare the smallest useful resolution and quality tier on the same brief. Include editing or reuse where suitable.",
                    severity="low",
                    evidence="estimated",
                    confidence="medium",
                    details={"size": size, "quality": params.get("quality")},
                )
        if not call.model and not any(
            item.field == "model" and item.origin == "request" for item in call.inputs
        ):
            add(
                call,
                "model.unresolved",
                "Model selection is not statically known",
                "The selected model comes from runtime data, an implicit default, or unsupported configuration logic.",
                "Bind the actual baseline model in the recipe before comparison. Keep the requested model, served model and provider in run records.",
                severity="info",
                details={"expression": call.model_expression},
            )
        if not prompts and call.kind in {"chat", "decision"}:
            add(
                call,
                "trace.prompt_unknown",
                "Prompt construction needs a binding",
                "The scanner found the AI call but could not recover its text prompt.",
                "Supply the reconstructed request in the recipe and inspect it before executing. Keep this part of the route marked unresolved.",
                severity="info",
            )

    seen: dict[str, CallSite] = {}
    for call in route.calls:
        signature = json.dumps(
            {"model": call.model, "request": call.request, "conditions": call.conditions},
            sort_keys=True,
        )
        if signature in seen and call.request:
            add(
                call,
                "workflow.duplicate_request",
                "The route repeats the same visible request",
                "Two call sites send the same visible payload on the same represented path. Repeated sampling may be intentional.",
                "If independent samples are unnecessary, share the result or use an application response cache with an explicit expiry policy.",
                evidence="estimated",
                confidence="medium",
                details={"earlier_call": seen[signature].id},
            )
        else:
            seen[signature] = call
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    return sorted(
        findings,
        key=lambda item: (
            item.category == "gap",
            order[item.severity],
            item.confidence != "high",
            item.rule_id,
            item.id,
        ),
    )
