"""Isolated recipe execution with explicit IO, accounting and acceptance evidence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import statistics
import uuid
from decimal import Decimal
from graphlib import CycleError, TopologicalSorter
from typing import Any, Callable

import httpx

from airoute.evaluator import acceptance, evaluate
from airoute.models import (
    CheckResult,
    Recipe,
    RecipeStep,
    RequestMetric,
    RunOptions,
    RunRecord,
    now_iso,
)
from airoute.openrouter import OpenRouterClient, OpenRouterError, Response, endpoint_for
from airoute.planner import PLACEHOLDER, template_variables

EventCallback = Callable[[dict], None]


def _lookup(context: dict, path: str) -> Any:
    if not re.fullmatch(r"[A-Za-z_][\w-]*(?:\.[\w-]+)*", path):
        raise ValueError(f"Unsupported binding {path!r}; only data paths are allowed")
    value: Any = context
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise ValueError(f"Missing fixture or previous step output: {path}")
    return value


def render_template(value: Any, context: dict, _depth: int = 0) -> Any:
    """A whole placeholder preserves its JSON type; interpolated values become text."""
    if _depth > 64:
        raise ValueError("Template nesting exceeds 64 levels")
    if isinstance(value, str):
        if len(value) > 8 * 1024 * 1024:
            raise ValueError("Template value exceeds 8 MiB")
        complete = PLACEHOLDER.fullmatch(value)
        if complete:
            return _lookup(context, complete.group(1).strip())
        return PLACEHOLDER.sub(
            lambda match: _as_text(_lookup(context, match.group(1).strip())), value
        )
    if isinstance(value, dict):
        return {key: render_template(item, context, _depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [render_template(item, context, _depth + 1) for item in value]
    return value


def _as_text(value: Any) -> str:
    return (
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    )


def _condition(step: RecipeStep, context: dict) -> bool:
    if step.when is None:
        return True
    condition = step.when
    try:
        current = _lookup(context, condition.path)
    except ValueError:
        if condition.op == "exists":
            return False
        raise
    if condition.op == "exists":
        return current is not None
    if condition.op == "equals":
        return current == condition.value
    if condition.op == "not_equals":
        return current != condition.value
    if condition.op in {"gt", "gte", "lt", "lte"}:
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in [current, condition.value]
        ):
            raise ValueError(f"Numeric condition for {step.id} needs finite numbers")
        return {
            "gt": current > condition.value,
            "gte": current >= condition.value,
            "lt": current < condition.value,
            "lte": current <= condition.value,
        }[condition.op]
    try:
        return condition.value in current
    except TypeError:
        raise ValueError(
            f"'contains' condition for {step.id} needs a string, list or object"
        ) from None


def validate_recipe(recipe: Recipe) -> list[RecipeStep]:
    if not recipe.steps or not recipe.cases:
        raise ValueError("A recipe requires at least one step and one case")
    ids = [step.id for step in recipe.steps]
    if len(ids) != len(set(ids)):
        raise ValueError("Recipe step IDs must be unique")
    if len({case.id for case in recipe.cases}) != len(recipe.cases):
        raise ValueError("Test case IDs must be unique")
    if any(not re.fullmatch(r"[A-Za-z_][\w-]*", name) for name in ids):
        raise ValueError(
            "Step IDs must start with a letter/underscore and contain only letters, digits, underscores or hyphens"
        )
    graph: dict[str, set[str]] = {}
    by_id = {step.id: step for step in recipe.steps}
    for step in recipe.steps:
        dependencies = set(step.depends_on)
        paths = template_variables(step.request)
        if step.when:
            paths.add(step.when.path)
        dependencies.update(
            path.split(".")[1]
            for path in paths
            if path.startswith("steps.") and len(path.split(".")) >= 3
        )
        missing = dependencies - set(ids)
        if missing:
            raise ValueError(f"{step.id} depends on missing steps: {', '.join(sorted(missing))}")
        if step.id in dependencies:
            raise ValueError(f"{step.id} cannot depend on itself")
        if len(step.fallback_models) > 5:
            raise ValueError("At most five explicit fallback models are allowed per step")
        if step.kind != "mock":
            endpoint_for(step.kind, step.request, step.endpoint)
        graph[step.id] = dependencies
    try:
        return [by_id[step_id] for step_id in TopologicalSorter(graph).static_order()]
    except CycleError:
        raise ValueError("Recipe dependencies contain a cycle") from None


def _model_for(step: RecipeStep, recipe: Recipe, options: RunOptions, variant: str) -> str:
    if variant == "baseline":
        model = step.model
    elif options.model:
        model = options.model
    elif step.kind == "chat":
        model = recipe.default_model
    else:
        model = step.model
    if not model:
        raise ValueError(
            f"{step.id}: {variant} model is unresolved. Set an exact OpenRouter model ID in the recipe."
        )
    return model


def _emit(callback: EventCallback | None, event: dict) -> None:
    if callback:
        # UI rendering cannot make a charged request disappear from the ledger.
        try:
            callback(event)
        except Exception:
            pass


async def run_recipe(
    recipe: Recipe,
    options: RunOptions,
    *,
    api_key: str | None = None,
    on_event: EventCallback | None = None,
    client: Any = None,
    should_stop: Callable[[], bool] | None = None,
) -> RunRecord:
    run = RunRecord(
        id="run-" + uuid.uuid4().hex[:12],
        recipe_name=recipe.name,
        route_id=recipe.route_id,
        options=options,
        recipe_snapshot=recipe.model_copy(deep=True),
    )
    run.warnings.append(
        "Synthetic route replay does not establish production cache rates or application integration correctness."
    )
    variants = ["baseline", "candidate"] if options.compare_current else ["candidate"]
    try:
        steps = validate_recipe(recipe)
        projected = len(steps) * len(recipe.cases) * options.repeats * len(variants)
        if projected > 10000:
            raise ValueError("Experiment exceeds 10,000 planned steps; split it into smaller runs")
        if not options.dry_run and recipe.unresolved:
            raise ValueError(
                "Resolve the recipe's explicit gaps before live execution: "
                + "; ".join(recipe.unresolved[:5])
            )
        if options.dry_run:
            run.warnings.extend(recipe.unresolved)
            return _dry_run(run, recipe, steps, variants, on_event)
        own_client = not isinstance(client, OpenRouterClient)
        router = (
            client
            if not own_client
            else OpenRouterClient(
                api_key,
                http_client=client if isinstance(client, httpx.AsyncClient) else None,
                timeout=options.timeout_seconds,
            )
        )
        if not router.api_key:
            raise ValueError(
                "Set OPENROUTER_API_KEY before explicitly executing a test; dry-run needs no key"
            )
        scenarios: list[dict] = []
        spent = Decimal(0)
        stopped = False
        try:
            # Validate all model IDs before the first paid request, including
            # fallback models and the code's baseline.
            for variant in variants:
                for step in steps:
                    if step.kind != "mock":
                        for model_id in [
                            _model_for(step, recipe, options, variant),
                            *step.fallback_models,
                        ]:
                            await router.validate_model(
                                step.kind,
                                model_id,
                                step.request,
                                reasoning_effort=options.reasoning_effort
                                if variant == "candidate"
                                else None,
                            )
            for repeat in range(options.repeats):
                for case in recipe.cases:
                    for variant in variants:
                        if stopped:
                            break
                        if should_stop and should_stop():
                            run.status = "stopped"
                            stopped = True
                            break
                        context: dict = {"input": case.variables, "steps": {}}
                        scenario = {
                            "case_id": case.id,
                            "repeat": repeat,
                            "variant": variant,
                            "completed": False,
                            "accepted": None,
                            "requests": [],
                        }
                        successful_metrics: list[RequestMetric] = []
                        last_output: Any = None
                        completed = True
                        for step in steps:
                            if should_stop and should_stop():
                                run.status = "stopped"
                                stopped = True
                                completed = False
                                break
                            try:
                                if not _condition(step, context):
                                    context["steps"][step.id] = {"skipped": True}
                                    continue
                                if step.kind == "mock":
                                    last_output = render_template(step.mock_response, context)
                                    context["steps"][step.id] = {
                                        "output": last_output,
                                        "mock": True,
                                    }
                                    continue
                                request = render_template(step.request, context)
                                if not isinstance(request, dict):
                                    raise ValueError("Step request must be an object")
                                initial_model = _model_for(step, recipe, options, variant)
                                accepted_request = False
                                sequence = [initial_model] * (
                                    step.retries + 1
                                ) + step.fallback_models
                                for attempt, selected_model in enumerate(sequence):
                                    metric = RequestMetric(
                                        id="req-" + uuid.uuid4().hex[:12],
                                        case_id=case.id,
                                        step_id=step.id,
                                        variant=variant,
                                        repeat=repeat,
                                        attempt=attempt,
                                        requested_model=selected_model,
                                        reasoning_effort=options.reasoning_effort
                                        if variant == "candidate"
                                        and options.reasoning_effort is not None
                                        else request.get("reasoning", {}).get("effort")
                                        if isinstance(request.get("reasoning"), dict)
                                        else request.get("reasoning_effort"),
                                    )
                                    prepared = await router.prepare(
                                        step.kind,
                                        selected_model,
                                        request,
                                        endpoint=step.endpoint,
                                        max_output_tokens=options.max_output_tokens,
                                        provider=options.provider,
                                        reasoning_effort=options.reasoning_effort
                                        if variant == "candidate"
                                        else None,
                                        stream=options.stream,
                                    )
                                    requested_reasoning = prepared.payload.get("reasoning")
                                    effort = (
                                        requested_reasoning.get("effort")
                                        if isinstance(requested_reasoning, dict)
                                        else prepared.payload.get("reasoning_effort")
                                    )
                                    metric.reasoning_effort = (
                                        effort if isinstance(effort, str) else None
                                    )
                                    reservation = Decimal(str(prepared.estimated_cost_usd))
                                    metric.estimated_cost_usd = prepared.estimated_cost_usd
                                    metric.metadata = {
                                        "pricing_snapshot": {
                                            **prepared.pricing,
                                            "captured_at": now_iso(),
                                        },
                                        "requested_parameters": {
                                            key: prepared.payload[key]
                                            for key in [
                                                "max_tokens",
                                                "max_output_tokens",
                                                "temperature",
                                                "reasoning",
                                                "reasoning_effort",
                                                "provider",
                                                "n",
                                                "size",
                                                "resolution",
                                                "quality",
                                            ]
                                            if key in prepared.payload
                                        },
                                        "request_hash": hashlib.sha256(
                                            json.dumps(prepared.payload, sort_keys=True).encode()
                                        ).hexdigest(),
                                        "input_token_bound": prepared.input_token_bound,
                                        "endpoint": prepared.endpoint,
                                        "source": step.source.model_dump() if step.source else None,
                                    }
                                    run.warnings.extend(
                                        w for w in prepared.warnings if w not in run.warnings
                                    )
                                    if should_stop and should_stop():
                                        run.status = "stopped"
                                        stopped = True
                                        completed = False
                                        break
                                    if spent + reservation > Decimal(str(options.budget_usd)):
                                        metric.status = "budget_blocked"
                                        metric.error = "Remaining budget is smaller than the conservative next-request reservation"
                                        run.requests.append(metric)
                                        scenario["requests"].append(metric.id)
                                        run.status = "budget_exhausted"
                                        completed = False
                                        stopped = True
                                        _emit(
                                            on_event,
                                            {"type": "request_end", "metric": metric.model_dump()},
                                        )
                                        break
                                    _emit(
                                        on_event,
                                        {
                                            "type": "request_start",
                                            "step_id": step.id,
                                            "case_id": case.id,
                                            "model": selected_model,
                                            "variant": variant,
                                        },
                                    )
                                    try:
                                        response = await router.send(prepared)
                                    except asyncio.CancelledError:
                                        metric.status = "error"
                                        metric.error = "Execution cancelled during a request; its charge is unconfirmed"
                                        run.requests.append(metric)
                                        scenario["requests"].append(metric.id)
                                        run.status = "cancelled"
                                        run.warnings.append(metric.error)
                                        stopped = True
                                        completed = False
                                        _emit(
                                            on_event,
                                            {"type": "request_end", "metric": metric.model_dump()},
                                        )
                                        break
                                    # Once a request was sent, retain its ledger entry
                                    # even if a malformed response breaks extraction.
                                    run.requests.append(metric)
                                    scenario["requests"].append(metric.id)
                                    try:
                                        _populate_metric(metric, response, step.kind)
                                    except (
                                        ValueError,
                                        TypeError,
                                        KeyError,
                                        AttributeError,
                                        OverflowError,
                                        RecursionError,
                                    ) as exc:
                                        metric.status = "error"
                                        metric.error = (
                                            f"Malformed provider response: {type(exc).__name__}"
                                        )
                                    if metric.cost_usd is None and metric.generation_id:
                                        try:
                                            generation = await router.generation(
                                                metric.generation_id
                                            )
                                            cost = _finite_number(generation.get("total_cost"))
                                            if cost is not None:
                                                metric.cost_usd = cost
                                                metric.metadata["billing_reconciliation"] = (
                                                    "generation endpoint"
                                                )
                                            if not metric.provider:
                                                metric.provider = generation.get("provider_name")
                                        except OpenRouterError:
                                            pass
                                    if metric.cost_usd is not None:
                                        spent += Decimal(str(metric.cost_usd))
                                    else:
                                        run.warnings.append(
                                            f"{metric.id}: charge unavailable; further requests stopped instead of counting it as free."
                                        )
                                        stopped = True
                                        run.status = "billing_unconfirmed"
                                    if metric.status == "ok":
                                        last_output = metric.output
                                        metric.checks.extend(
                                            evaluate(
                                                last_output,
                                                [
                                                    check
                                                    for check in case.checks
                                                    if check.step_id == step.id
                                                ],
                                                step.id,
                                            )
                                        )
                                        context["steps"][step.id] = {
                                            "output": last_output,
                                            "usage": metric.raw_usage,
                                            "model": metric.served_model or metric.requested_model,
                                        }
                                        successful_metrics.append(metric)
                                        accepted_request = True
                                    _emit(
                                        on_event,
                                        {"type": "request_end", "metric": metric.model_dump()},
                                    )
                                    if spent >= Decimal(str(options.budget_usd)):
                                        stopped = True
                                        run.status = (
                                            "budget_exhausted"
                                            if spent == Decimal(str(options.budget_usd))
                                            else "budget_exceeded"
                                        )
                                        if run.status == "budget_exceeded":
                                            run.warnings.append(
                                                "Reported charges exceeded the local reservation/budget. No further requests were sent."
                                            )
                                    if not stopped and should_stop and should_stop():
                                        run.status = "stopped"
                                        stopped = True
                                    if accepted_request or stopped:
                                        break
                                if not accepted_request:
                                    completed = False
                                    break
                                if stopped and step is not steps[-1]:
                                    completed = False
                                    break
                            except (ValueError, OpenRouterError, TypeError) as exc:
                                run.warnings.append(f"{case.id}/{variant}/{step.id}: {exc}")
                                completed = False
                                stopped = True
                                run.status = "blocked"
                                break
                        all_checks = [
                            check for metric in successful_metrics for check in metric.checks
                        ]
                        if completed:
                            final_checks = evaluate(
                                last_output,
                                [check for check in case.checks if check.step_id is None],
                                steps[-1].id,
                            )
                            if successful_metrics:
                                successful_metrics[-1].checks.extend(final_checks)
                            all_checks.extend(final_checks)
                            # Required step checks on a skipped branch don't count
                            # as success and must remain visibly unevaluated.
                            checked_steps = {metric.step_id for metric in successful_metrics}
                            if any(
                                check.step_id and check.step_id not in checked_steps
                                for check in case.checks
                            ):
                                all_checks.append(
                                    CheckResult(
                                        kind="coverage",
                                        passed=None,
                                        detail="Some step-specific acceptance checks were not exercised by this branch.",
                                    )
                                )
                        scenario["completed"] = completed
                        scenario["accepted"] = acceptance(all_checks) if completed else False
                        scenarios.append(scenario)
                    if stopped:
                        break
                if stopped:
                    break
            run.summary = summarize(run.requests, scenarios)
            run.summary["scenarios"] = scenarios
            run.summary["planned_scenarios"] = len(recipe.cases) * options.repeats * len(variants)
            run.summary["output_cap"] = options.max_output_tokens
            run.warnings.append(
                "Both variants use the experiment's output cap and controlled provider routing; this is a bounded replay of the code configuration."
            )
        finally:
            if own_client:
                await router.__aexit__(None, None, None)
    except (ValueError, OpenRouterError, TypeError) as exc:
        run.status = "blocked"
        run.warnings.append(str(exc))
    run.finished_at = now_iso()
    if not run.summary:
        run.summary = summarize(run.requests, [])
    _emit(on_event, {"type": "status", "message": run.status, "run_id": run.id})
    return run


def _dry_run(
    run: RunRecord,
    recipe: Recipe,
    steps: list[RecipeStep],
    variants: list[str],
    callback: EventCallback | None,
) -> RunRecord:
    for repeat in range(run.options.repeats):
        for case in recipe.cases:
            for variant in variants:
                context = {"input": case.variables, "steps": {}}
                for step in steps:
                    if step.kind == "mock":
                        try:
                            context["steps"][step.id] = {
                                "output": render_template(step.mock_response, context)
                            }
                        except ValueError:
                            context["steps"][step.id] = {"output": "[unresolved mock fixture]"}
                        continue
                    try:
                        model = _model_for(step, recipe, run.options, variant)
                    except ValueError as exc:
                        model = "[unresolved]"
                        run.warnings.append(str(exc))
                    try:
                        request = render_template(step.request, context)
                    except ValueError as exc:
                        request = step.request
                        run.warnings.append(str(exc))
                    metric = RequestMetric(
                        id="plan-" + uuid.uuid4().hex[:12],
                        case_id=case.id,
                        step_id=step.id,
                        variant=variant,
                        repeat=repeat,
                        requested_model=model,
                        status="dry_run",
                        metadata={
                            "request_preview": request,
                            "input_character_count": len(json.dumps(request, ensure_ascii=False)),
                            "branch_condition": step.when.model_dump() if step.when else None,
                            "estimate_only": True,
                        },
                    )
                    run.requests.append(metric)
                    context["steps"][step.id] = {"output": "[previous model output: not executed]"}
                    _emit(callback, {"type": "request_end", "metric": metric.model_dump()})
    run.status = "dry_run"
    run.finished_at = now_iso()
    run.summary = summarize(run.requests, [])
    run.warnings.append(
        "Dry run: no API calls, no price lookup and no measured tokens, costs, speed or quality."
    )
    _emit(callback, {"type": "status", "message": "dry_run", "run_id": run.id})
    return run


def _finite_number(value: Any, integer: bool = False) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or value < 0:
        return None
    try:
        if not math.isfinite(value):
            return None
    except OverflowError:
        return None
    if integer:
        return int(value) if int(value) == value else None
    return float(value)


def _populate_metric(metric: RequestMetric, response: Response, kind: str) -> None:
    body = response.body
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    metric.raw_usage = usage
    metric.cost_usd = _finite_number(usage.get("cost"))
    metric.generation_id = body.get("id") if isinstance(body.get("id"), str) else None
    metric.served_model = body.get("model") if isinstance(body.get("model"), str) else None
    metric.provider = body.get("provider") if isinstance(body.get("provider"), str) else None
    metric.status = "error" if response.error else "ok"
    metric.error = response.error
    metric.latency_ms = response.latency_ms
    metric.ttft_ms = response.ttft_ms
    metric.input_tokens = _finite_number(
        usage.get("prompt_tokens", usage.get("input_tokens")), True
    )
    metric.output_tokens = _finite_number(
        usage.get("completion_tokens", usage.get("output_tokens")), True
    )
    input_detail = usage.get("prompt_tokens_details", usage.get("input_tokens_details", {})) or {}
    output_detail = (
        usage.get("completion_tokens_details", usage.get("output_tokens_details", {})) or {}
    )
    input_detail = input_detail if isinstance(input_detail, dict) else {}
    output_detail = output_detail if isinstance(output_detail, dict) else {}
    metric.cache_read_tokens = _finite_number(
        input_detail.get("cached_tokens", usage.get("cache_read_input_tokens")), True
    )
    metric.cache_write_tokens = _finite_number(
        input_detail.get("cache_write_tokens", usage.get("cache_creation_input_tokens")), True
    )
    metric.reasoning_tokens = _finite_number(
        output_detail.get("reasoning_tokens", usage.get("reasoning_tokens")), True
    )
    routing = body.get("openrouter_metadata")
    if isinstance(routing, dict):
        metric.effective_reasoning = routing.get("reasoning") or routing.get("reasoning_effort")
        metric.metadata["router_metadata"] = routing
    try:
        metric.output = extract_output(body, kind)
        if metric.output is None or metric.output == "" or metric.output == []:
            metric.status = "error"
            metric.error = metric.error or f"Provider response has no valid {kind} output"
    except (ValueError, TypeError, KeyError, AttributeError):
        metric.status = "error"
        metric.error = "Provider response contains malformed output"
    choices = body.get("choices")
    first_choice = (
        choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    )
    finish = first_choice.get("finish_reason")
    finish = finish if isinstance(finish, str) else None
    if body.get("status") == "incomplete":
        details = body.get("incomplete_details")
        finish = (
            "max_tokens"
            if isinstance(details, dict) and details.get("reason") == "max_output_tokens"
            else "incomplete"
        )
    if finish in {"length", "max_tokens", "content_filter", "incomplete"}:
        metric.metadata["finish_reason"] = finish
        metric.checks.append(
            CheckResult(kind="completion", passed=False, detail=f"Generation ended with {finish}")
        )
    # Reasoning is a subset of completion tokens, never an extra billed total.
    if (
        response.generation_ms
        and metric.output_tokens is not None
        and metric.reasoning_tokens is not None
    ):
        audio = _finite_number(output_detail.get("audio_tokens", 0), True)
        image = _finite_number(output_detail.get("image_tokens", 0), True)
        if audio is not None and image is not None:
            visible = metric.output_tokens - metric.reasoning_tokens - audio - image
            if visible >= 0:
                metric.tokens_per_second = visible / (response.generation_ms / 1000)
    metric.metadata["cache_state"] = (
        "hit"
        if metric.cache_read_tokens and metric.cache_read_tokens > 0
        else "miss"
        if metric.cache_read_tokens == 0
        else "unavailable"
    )
    metric.metadata["throughput_definition"] = (
        "Visible completion tokens / first-to-last visible streaming output interval; unavailable without separated token counts."
    )


def extract_output(body: dict, kind: str) -> Any:
    if kind == "decision":
        return body.get("answers") if isinstance(body.get("answers"), dict) else None
    if kind == "rerank":
        return body.get("results") if isinstance(body.get("results"), list) else None
    if kind == "embedding":
        return body.get("data") if isinstance(body.get("data"), list) else None
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message", {})
        if not isinstance(message, dict):
            return None
        if message.get("tool_calls") or message.get("images"):
            return message
        content = message.get("content", "")
        return content if isinstance(content, (str, list)) else None
    if kind == "image":
        return body.get("data") if isinstance(body.get("data"), list) else None
    if "output" in body:
        items = body.get("output", [])
        if not isinstance(items, list):
            return None
        if any(
            isinstance(item, dict) and item.get("type") in {"function_call", "tool_call"}
            for item in items
        ):
            return items
        chunks = [
            content.get("text", "")
            for item in items
            if isinstance(item, dict)
            for content in (item.get("content") if isinstance(item.get("content"), list) else [])
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}
        ]
        if any(not isinstance(chunk, str) for chunk in chunks):
            raise ValueError("Responses text parts must be strings")
        return "".join(chunks) if chunks else None
    return body.get("output_text")


def summarize(metrics: list[RequestMetric], scenarios: list[dict]) -> dict[str, Any]:
    real = [m for m in metrics if m.status in {"ok", "error"}]
    costs = [m.cost_usd for m in real if m.cost_usd is not None]
    unknown = sum(m.cost_usd is None for m in real)
    total = sum(costs) if not unknown else None
    latencies = [m.latency_ms for m in real if m.latency_ms is not None]
    accepted = sum(s.get("accepted") is True for s in scenarios)
    checked = sum(s.get("accepted") is not None for s in scenarios)
    result: dict[str, Any] = {
        "requests": len(metrics),
        "successful_requests": sum(m.status == "ok" for m in metrics),
        "failed_requests": sum(m.status == "error" for m in metrics),
        "dry_run_requests": sum(m.status == "dry_run" for m in metrics),
        "total_cost_usd": total,
        "known_cost_usd": sum(costs),
        "unknown_cost_requests": unknown,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": sorted(latencies)[math.ceil(len(latencies) * 0.95) - 1]
        if len(latencies) >= 20
        else None,
        "latency_samples": len(latencies),
        "completed_routes": sum(s.get("completed") is True for s in scenarios),
        "acceptable_routes": accepted,
        "quality_unverified_routes": sum(s.get("accepted") is None for s in scenarios),
        "quality_pass_rate": accepted / checked if checked else None,
        "cost_per_acceptable_result_usd": total / accepted
        if total is not None and accepted
        else None,
    }
    for field in [
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
    ]:
        values = [getattr(m, field) for m in real]
        result[field] = sum(values) if values and all(v is not None for v in values) else None
    result["cache_hit_rate"] = (
        result["cache_read_tokens"] / result["input_tokens"]
        if result["cache_read_tokens"] is not None and result["input_tokens"]
        else None
    )
    variants = sorted({m.variant for m in metrics})
    if len(variants) > 1:
        result["variants"] = {
            variant: summarize(
                [m for m in metrics if m.variant == variant],
                [s for s in scenarios if s["variant"] == variant],
            )
            for variant in variants
        }
    return result
