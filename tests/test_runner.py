from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from airoute import DEFAULT_MODEL
from airoute.evaluator import acceptance, evaluate
from airoute.models import Condition, QualityCheck, Recipe, RecipeStep, RunOptions, TestCase
from airoute.openrouter import OpenRouterClient
from airoute.runner import render_template, run_recipe, validate_recipe


def recipe(**kwargs):
    return Recipe(
        name="ticket",
        route_id="ticket",
        steps=[
            RecipeStep(
                id="answer",
                model="vendor/current",
                request={"messages": [{"role": "user", "content": "{{input.question}}"}]},
            )
        ],
        cases=[
            TestCase(
                id="one",
                name="One",
                variables={"question": "What is 2+2?"},
                checks=[QualityCheck(kind="equals", expected="4")],
            )
        ],
        **kwargs,
    )


def transport(handler=None, price="0.000001", usage=None, generation=None):
    sent = []
    usage = (
        usage
        if usage is not None
        else {
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 4},
            "prompt_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 0},
            "cost": 0.002,
        }
    )

    def respond(request):
        if request.method == "GET" and request.url.path == "/api/v1/models":
            assert request.url.params["output_modalities"] == "all"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": model,
                            "name": model,
                            "architecture": {
                                "output_modalities": ["text"],
                                "input_modalities": ["text"],
                            },
                            "supported_parameters": [
                                "reasoning",
                                "temperature",
                                "tools",
                                "response_format",
                            ],
                            "context_length": 32768,
                        }
                        for model in [DEFAULT_MODEL, "vendor/current", "vendor/fallback"]
                    ]
                },
            )
        if request.url.path.endswith("/endpoints"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "endpoints": [
                            {
                                "provider_name": "fixture-provider",
                                "pricing": {
                                    "prompt": price,
                                    "completion": price,
                                    "request": "0",
                                    "input_cache_write": price,
                                },
                                "supported_parameters": [
                                    "reasoning",
                                    "temperature",
                                    "tools",
                                    "response_format",
                                ],
                            }
                        ]
                    }
                },
            )
        if request.method == "POST":
            payload = json.loads(request.content)
            sent.append(payload)
            if handler:
                return handler(payload, len(sent))
            return httpx.Response(
                200,
                json={
                    "id": "gen-example",
                    "model": payload["model"],
                    "provider": "fixture-provider",
                    "choices": [{"message": {"content": "4"}, "finish_reason": "stop"}],
                    "usage": usage,
                },
            )
        if request.url.path == "/api/v1/generation":
            if generation is not None:
                return httpx.Response(200, json={"data": generation})
            return httpx.Response(404, json={})
        raise AssertionError(str(request.url))

    return httpx.MockTransport(respond), sent


async def test_dry_run_does_not_contact_catalog_or_require_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient(http_client=http) as client:
            result = await run_recipe(
                recipe(unresolved=["runtime binding"]), RunOptions(), client=client
            )
    assert result.status == "dry_run"
    assert sent == []
    assert result.requests[0].input_tokens is None
    assert result.requests[0].cost_usd is None
    assert any("runtime binding" in message for message in result.warnings)


async def test_live_baseline_preserved_and_reasoning_never_double_counted():
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(
                recipe(),
                RunOptions(dry_run=False, compare_current=True, stream=False),
                client=client,
            )
    assert result.status == "completed"
    assert [request["model"] for request in sent] == ["vendor/current", DEFAULT_MODEL]
    assert result.summary["total_cost_usd"] == 0.004
    assert result.summary["output_tokens"] == 10
    assert result.summary["reasoning_tokens"] == 8
    assert result.summary["acceptable_routes"] == 2
    assert result.summary["cost_per_acceptable_result_usd"] == 0.002
    assert result.summary["cache_hit_rate"] == 0.5
    assert result.summary["p95_latency_ms"] is None
    assert all(request["provider"]["allow_fallbacks"] is False for request in sent)


async def test_budget_reservation_blocks_before_first_paid_call():
    mock, sent = transport(price="0.1")
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(
                recipe(), RunOptions(dry_run=False, budget_usd=0.1, stream=False), client=client
            )
    assert result.status == "budget_exhausted"
    assert not sent
    assert result.requests[0].status == "budget_blocked"


async def test_missing_cost_stops_repeats_and_stays_unknown():
    mock, sent = transport(usage={"prompt_tokens": 20, "completion_tokens": 1})
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(
                recipe(), RunOptions(dry_run=False, repeats=5, stream=False), client=client
            )
    assert result.status == "billing_unconfirmed"
    assert len(sent) == 1
    assert result.summary["total_cost_usd"] is None
    assert result.summary["unknown_cost_requests"] == 1
    assert result.summary["cache_read_tokens"] is None
    assert result.summary["cost_per_acceptable_result_usd"] is None


async def test_dependencies_mock_tools_and_conditions_use_actual_previous_output():
    value = Recipe(
        name="chain",
        route_id="chain",
        steps=[
            RecipeStep(
                id="classify",
                model="vendor/current",
                request={"messages": [{"role": "user", "content": "Classify"}]},
            ),
            RecipeStep(
                id="lookup",
                kind="mock",
                depends_on=["classify"],
                mock_response={"document": "Fixture facts"},
            ),
            RecipeStep(
                id="write",
                model="vendor/current",
                depends_on=["lookup"],
                when=Condition(path="steps.classify.output", value="4"),
                request={
                    "messages": [{"role": "user", "content": "{{steps.lookup.output.document}}"}]
                },
            ),
            RecipeStep(
                id="skip",
                model="vendor/current",
                when=Condition(path="steps.classify.output", value="other"),
                request={"messages": [{"role": "user", "content": "Never send"}]},
            ),
        ],
        cases=[TestCase(id="one", name="One", checks=[QualityCheck(kind="equals", expected="4")])],
    )
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(value, RunOptions(dry_run=False, stream=False), client=client)
    assert result.status == "completed"
    assert len(sent) == 2
    assert sent[1]["messages"][0]["content"] == "Fixture facts"
    assert result.summary["acceptable_routes"] == 1


async def test_retries_account_for_failed_attempt_cost():
    value = recipe()
    value.steps[0].retries = 1

    def handler(payload, count):
        if count == 1:
            return httpx.Response(
                503, json={"error": {"message": "Temporary error"}, "usage": {"cost": 0.001}}
            )
        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [{"message": {"content": "4"}}],
                "usage": {"cost": 0.002},
            },
        )

    mock, sent = transport(handler)
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(value, RunOptions(dry_run=False, stream=False), client=client)
    assert len(sent) == 2
    assert result.summary["total_cost_usd"] == 0.003
    assert result.summary["failed_requests"] == 1
    assert result.summary["acceptable_routes"] == 1


async def test_unresolved_behavior_blocks_live_without_network():
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(
                recipe(unresolved=["runtime branch"]), RunOptions(dry_run=False), client=client
            )
    assert result.status == "blocked"
    assert not sent


async def test_truncated_output_is_not_accepted_even_if_text_matches():
    def handler(payload, count):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "4"}, "finish_reason": "length"}],
                "usage": {"cost": 0.002},
            },
        )

    mock, _ = transport(handler)
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await run_recipe(
                recipe(), RunOptions(dry_run=False, stream=False), client=client
            )
    assert result.summary["acceptable_routes"] == 0


def test_templates_preserve_types_and_cannot_execute_code():
    context = {"input": {"data": [1, 2]}, "steps": {"first": {"output": {"label": "yes"}}}}
    assert render_template("{{input.data}}", context) == [1, 2]
    assert render_template("Data: {{input.data}}", context) == "Data: [1, 2]"
    assert render_template("{{steps.first.output.label}}", context) == "yes"
    with pytest.raises(ValueError):
        render_template("{{__import__('os').system('whoami')}}", context)


def test_recipe_cycle_and_unknown_dependency_rejected():
    value = recipe()
    value.steps[0].depends_on = ["missing"]
    with pytest.raises(ValueError, match="missing steps"):
        validate_recipe(value)
    value.steps[0].depends_on = ["answer"]
    with pytest.raises(ValueError, match="itself"):
        validate_recipe(value)


def test_missing_or_human_oracle_is_unverified_and_external_schema_refs_blocked():
    assert acceptance([]) is None
    assert acceptance(evaluate("answer", [QualityCheck(kind="human")], "answer")) is None
    checks = evaluate(
        "{}",
        [QualityCheck(kind="json_schema", expected={"$ref": "https://example.org/schema"})],
        "answer",
    )
    assert checks[0].passed is False
    assert "External" in checks[0].detail


def test_regex_backtracking_has_a_timeout():
    checks = evaluate(
        "a" * 20000 + "!", [QualityCheck(kind="regex", expected="^(a|aa)+$")], "answer"
    )
    assert checks[0].passed is False


@pytest.mark.parametrize(
    "kind,modality,path,payload,result",
    [
        (
            "decision",
            "decisions",
            "/api/alpha/decisions",
            {
                "state": "A support ticket",
                "questions": {
                    "team": {
                        "type": "choice",
                        "instructions": "Choose team",
                        "criteria": {"support": "Support", "sales": "Sales"},
                    }
                },
            },
            {"answers": {"team": {"choice": "support", "confidence": 0.95}}},
        ),
        (
            "embedding",
            "embeddings",
            "/api/v1/embeddings",
            {"input": "Document"},
            {"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
        ),
        (
            "rerank",
            "rerank",
            "/api/v1/rerank",
            {"query": "Question", "documents": ["First", "Second"]},
            {"results": [{"index": 1, "relevance_score": 0.9}]},
        ),
        (
            "image",
            "image",
            "/api/v1/images",
            {"prompt": "A compass"},
            {"data": [{"b64_json": "aW1hZ2U=", "media_type": "image/png"}]},
        ),
    ],
)
async def test_native_modalities_execute_correct_endpoint_and_account_usage(
    kind, modality, path, payload, result
):
    sent = []
    model_id = "vendor/" + kind

    def respond(request):
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [{"id": model_id, "architecture": {"output_modalities": [modality]}}]
                },
            )
        if request.url.path.endswith("/endpoints"):
            pricing = (
                [{"billable": "output_image", "unit": "image", "cost_usd": 0.01}]
                if kind == "image"
                else {"prompt": "0.000001", "completion": "0", "request": "0"}
            )
            return httpx.Response(
                200,
                json={"data": {"endpoints": [{"provider_name": "fixture", "pricing": pricing}]}},
            )
        assert request.url.path == path
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                **result,
                "model": model_id,
                "usage": {"input_tokens": 50, "output_tokens": 5, "cost": 0.001},
            },
        )

    value = Recipe(
        name=kind,
        route_id=kind,
        steps=[RecipeStep(id="call", kind=kind, model=model_id, request=payload)],
        cases=[TestCase(id="one", name="One", checks=[QualityCheck(kind="human")])],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(value, RunOptions(dry_run=False), client=client)
    assert run.status == "completed", run.warnings
    assert len(sent) == 1
    assert run.summary["total_cost_usd"] == 0.001
    assert run.summary["input_tokens"] == 50
    assert run.summary["quality_unverified_routes"] == 1
    assert run.requests[0].ttft_ms is None
    assert run.requests[0].tokens_per_second is None


async def test_unknown_baseline_aborts_before_any_paid_request():
    value = recipe()
    value.steps[0].model = "current"
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(
                value, RunOptions(dry_run=False, compare_current=True), client=client
            )
    assert run.status == "blocked"
    assert not sent
    assert any("vendor/current" in warning for warning in run.warnings)


async def test_recipe_snapshot_is_independent_and_numeric_branch_supported():
    value = recipe()
    value.steps[0].when = Condition(path="input.score", op="gte", value=0.8)
    value.cases[0].variables["score"] = 0.9
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(value, RunOptions(dry_run=False, stream=False), client=client)
    value.cases[0].variables["score"] = 0.1
    assert run.recipe_snapshot.cases[0].variables["score"] == 0.9
    assert len(sent) == 1


async def test_cancelled_request_is_preserved_as_an_unconfirmed_charge():
    class CancelledClient(OpenRouterClient):
        async def send(self, prepared):
            raise asyncio.CancelledError

    mock, _ = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with CancelledClient("test-key", http_client=http) as client:
            run = await run_recipe(recipe(), RunOptions(dry_run=False, stream=False), client=client)
    assert run.status == "cancelled"
    assert len(run.requests) == 1
    assert run.requests[0].status == "error"
    assert run.summary["unknown_cost_requests"] == 1


async def test_graceful_stop_keeps_charge_and_does_not_start_next_request():
    stop = False

    def handler(payload, count):
        nonlocal stop
        stop = True
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "4"}}], "usage": {"cost": 0.002}}
        )

    mock, sent = transport(handler)
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(
                recipe(),
                RunOptions(dry_run=False, repeats=4, stream=False),
                client=client,
                should_stop=lambda: stop,
            )
    assert run.status == "stopped"
    assert len(sent) == 1
    assert run.summary["total_cost_usd"] == 0.002
    assert run.summary["acceptable_routes"] == 1


@pytest.mark.parametrize(
    "body",
    [
        {"usage": {"cost": 0.03}},
        {"output": [{"content": [{"type": "output_text", "text": 123}]}], "usage": {"cost": 0.03}},
    ],
)
async def test_malformed_output_preserves_paid_ledger_and_is_never_accepted(body):
    value = recipe()
    value.cases[0].checks = [QualityCheck(kind="not_contains", expected="wrong")]
    mock, sent = transport(lambda payload, count: httpx.Response(200, json=body))
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(value, RunOptions(dry_run=False, stream=False), client=client)
    assert len(sent) == 1
    assert run.summary["known_cost_usd"] == 0.03
    assert run.summary["total_cost_usd"] == 0.03
    assert run.summary["acceptable_routes"] == 0
    assert run.requests[0].status == "error"


async def test_malformed_reconciliation_metadata_returns_unknown_charge_record():
    mock, sent = transport(usage={"prompt_tokens": 10, "completion_tokens": 1}, generation=[])
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(recipe(), RunOptions(dry_run=False, stream=False), client=client)
    assert len(sent) == 1
    assert run.status == "billing_unconfirmed"
    assert len(run.requests) == 1
    assert run.summary["total_cost_usd"] is None


async def test_candidate_modality_mismatch_is_found_before_baseline_spend():
    sent = []

    def respond(request):
        assert request.method == "GET" and request.url.path == "/api/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "vendor/image", "architecture": {"output_modalities": ["image"]}},
                    {"id": DEFAULT_MODEL, "architecture": {"output_modalities": ["text"]}},
                ]
            },
        )

    value = Recipe(
        name="image",
        route_id="image",
        steps=[
            RecipeStep(id="call", kind="image", model="vendor/image", request={"prompt": "A tree"})
        ],
        cases=[TestCase(id="one", name="One")],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(
                value,
                RunOptions(dry_run=False, compare_current=True, model=DEFAULT_MODEL),
                client=client,
            )
    assert run.status == "blocked"
    assert not sent
    assert not run.requests
    assert any("image" in warning and "does not advertise" in warning for warning in run.warnings)


async def test_requested_reasoning_is_captured_after_source_translation():
    value = recipe()
    value.steps[0].request["reasoning_effort"] = "high"
    mock, sent = transport()
    async with httpx.AsyncClient(transport=mock) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            run = await run_recipe(value, RunOptions(dry_run=False, stream=False), client=client)
    assert sent[0]["reasoning"]["effort"] == "high"
    assert "reasoning_effort" not in sent[0]
    assert run.requests[0].reasoning_effort == "high"


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#"},
        {"type": "string", "pattern": "^(a|aa)+$"},
        {"$defs": {"node": {"$ref": "#/$defs/node"}}, "$ref": "#/$defs/node"},
    ],
)
def test_recursive_or_regex_json_schemas_are_rejected_without_hanging(schema):
    checks = evaluate(
        '"' + "a" * 10000 + '!"', [QualityCheck(kind="json_schema", expected=schema)], "answer"
    )
    assert checks[0].passed is False


def test_acyclic_local_schema_reference_remains_supported():
    schema = {
        "$defs": {"label": {"enum": ["yes", "no"]}},
        "type": "object",
        "properties": {"label": {"$ref": "#/$defs/label"}},
        "required": ["label"],
    }
    checks = evaluate(
        '{"label":"yes"}', [QualityCheck(kind="json_schema", expected=schema)], "answer"
    )
    assert checks[0].passed is True
