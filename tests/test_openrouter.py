import json
from decimal import Decimal

import httpx
import pytest

from airoute.openrouter import OpenRouterClient, PreparedRequest, endpoint_for, reserve_cost
from airoute.runner import _populate_metric
from airoute.models import RequestMetric


@pytest.mark.parametrize("price", [None, "NaN", "-1", "Infinity", "unknown"])
def test_invalid_or_missing_pricing_cannot_spend(price):
    with pytest.raises(ValueError):
        reserve_cost({"messages": []}, "chat", {"prompt": price, "completion": "0.01"}, 10)


def test_fee_cache_write_and_reasoning_headroom_included():
    bound, pricing, tokens = reserve_cost(
        {"messages": []},
        "chat",
        {"prompt": "0.01", "completion": "0.02", "input_cache_write": "0.03", "request": "0.5"},
        10,
    )
    assert bound == Decimal(tokens) * Decimal("0.03") + Decimal("0.02") * 20 + Decimal("0.5")
    assert pricing["reserved_output_tokens"] == 20


def test_image_count_and_all_price_tiers_are_reserved():
    value, _, _ = reserve_cost(
        {"prompt": "image", "n": 2},
        "image",
        [
            {"billable": "output_image", "unit": "image", "cost_usd": 0.04},
            {"billable": "output_image", "unit": "image", "cost_usd": 0.08, "variant": "4k"},
        ],
        512,
    )
    assert value == Decimal(".24")
    with pytest.raises(ValueError):
        reserve_cost(
            {"prompt": "image"},
            "image",
            [{"billable": "output_image", "unit": "opaque", "cost_usd": 0.04}],
            512,
        )


def test_endpoints_are_fixed_and_decisions_uses_alpha_path():
    assert endpoint_for("decision", {}) == "/api/alpha/decisions"
    assert endpoint_for("image", {}) == "/api/v1/images"
    assert endpoint_for("image", {"messages": []}) == "/api/v1/chat/completions"
    with pytest.raises(ValueError):
        endpoint_for("chat", {}, "https://evil.example/api")


async def test_sse_usage_is_collected_after_last_content_and_throughput_separates_reasoning():
    events = [
        {
            "id": "gen-stream",
            "model": "vendor/model",
            "choices": [{"delta": {"role": "assistant"}}],
        },
        {"choices": [{"delta": {"reasoning": "hidden"}}]},
        {"choices": [{"delta": {"content": "Hello"}}]},
        {"choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}]},
        {
            "provider": "fixture",
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 12,
                "completion_tokens_details": {"reasoning_tokens": 10},
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 20},
                "cost": 0.001,
            },
        },
    ]
    content = (
        "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, text=content, headers={"Content-Type": "text/event-stream"}
            )
        )
    ) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            response = await client.send(
                PreparedRequest("/api/v1/chat/completions", {"stream": True}, 0.01, 20)
            )
    metric = RequestMetric(
        id="request", case_id="case", step_id="step", requested_model="vendor/model"
    )
    _populate_metric(metric, response, "chat")
    assert metric.output == "Hello there"
    assert metric.ttft_ms is not None
    assert metric.reasoning_tokens == 10
    assert metric.output_tokens == 12
    assert metric.cost_usd == 0.001
    assert metric.cache_write_tokens == 20
    assert metric.metadata["cache_state"] == "miss"
    assert metric.tokens_per_second is not None


async def test_image_capabilities_are_checked_and_provider_request_is_supported():
    recorded = []

    def handler(request):
        recorded.append(request)
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "vendor/image", "architecture": {"output_modalities": ["image"]}}
                    ]
                },
            )
        if request.url.path.endswith("/endpoints"):
            return httpx.Response(
                200,
                json={
                    "endpoints": [
                        {
                            "provider_tag": "image-provider",
                            "supported_parameters": {
                                "n": {"type": "range", "min": 1, "max": 2},
                                "quality": {"type": "enum", "values": ["low"]},
                            },
                            "pricing": [
                                {"billable": "output_image", "unit": "image", "cost_usd": 0.04}
                            ],
                        }
                    ]
                },
            )
        raise AssertionError(request.url)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            prepared = await client.prepare(
                "image", "vendor/image", {"prompt": "A tree", "n": 2, "quality": "low"}
            )
            assert prepared.estimated_cost_usd == 0.08
            assert prepared.payload["provider"] == {
                "only": ["image-provider"],
                "allow_fallbacks": False,
            }
            with pytest.raises(ValueError, match="range"):
                await client.prepare("image", "vendor/image", {"prompt": "A tree", "n": 3})
            with pytest.raises(ValueError, match="text"):
                await client.prepare("chat", "vendor/image", {"messages": []})
    assert all(request.method == "GET" for request in recorded)


async def test_multiple_chat_choices_are_rejected_before_inference():
    def respond(request):
        assert request.method == "GET" and request.url.path == "/api/v1/models"
        return httpx.Response(
            200,
            json={"data": [{"id": "vendor/text", "architecture": {"output_modalities": ["text"]}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            with pytest.raises(ValueError, match="n=1"):
                await client.prepare(
                    "chat",
                    "vendor/text",
                    {"messages": [{"role": "user", "content": "hello"}], "n": 10},
                )


async def test_broken_stream_keeps_generation_id_for_reconciling_charge():
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"id":"gen-partial","choices":[{"delta":{"content":"partial"}}]}\n\n'
            raise httpx.ReadError("stream interrupted")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, stream=BrokenStream(), headers={"Content-Type": "text/event-stream"}
            )
        )
    ) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            result = await client.send(
                PreparedRequest("/api/v1/chat/completions", {"stream": True}, 0.01, 10)
            )
    assert result.body["id"] == "gen-partial"
    assert result.body["choices"][0]["message"]["content"] == "partial"
    assert result.error is not None


def test_malformed_optional_provider_telemetry_does_not_discard_billed_cost():
    from airoute.openrouter import Response

    metric = RequestMetric(id="a", case_id="case", step_id="step", requested_model="vendor/model")
    _populate_metric(
        metric,
        Response(
            {
                "id": ["bad"],
                "choices": [None],
                "usage": {
                    "prompt_tokens_details": [],
                    "completion_tokens_details": "unknown",
                    "cost": 0.03,
                },
            },
            10,
        ),
        "chat",
    )
    assert metric.cost_usd == 0.03
    assert metric.generation_id is None
    assert metric.cache_read_tokens is None


async def test_clean_eof_without_stream_termination_keeps_cost_but_fails_output():
    content = (
        'data: {"id":"partial","choices":[{"delta":{"content":"4"}}],"usage":{"cost":0.03}}\n\n'
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, text=content, headers={"Content-Type": "text/event-stream"}
            )
        )
    ) as http:
        async with OpenRouterClient("test-key", http_client=http) as client:
            response = await client.send(
                PreparedRequest("/api/v1/chat/completions", {"stream": True}, 0.1, 10)
            )
    metric = RequestMetric(id="a", case_id="case", step_id="step", requested_model="vendor/model")
    _populate_metric(metric, response, "chat")
    assert metric.status == "error"
    assert metric.cost_usd == 0.03
    assert metric.output == "4"
