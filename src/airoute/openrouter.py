"""OpenRouter transport, live catalog and conservative per-request cost reservations.

Only fixed OpenRouter endpoints are reachable. The caller may inject an httpx
client for offline tests; recipes cannot change hosts or supply credentials.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import quote

import httpx

BASE = "https://openrouter.ai"
ENDPOINTS = {
    "chat": "/api/v1/chat/completions",
    "image": "/api/v1/images",
    "decision": "/api/alpha/decisions",
    "embedding": "/api/v1/embeddings",
    "rerank": "/api/v1/rerank",
    "responses": "/api/v1/responses",
}
OPTIONAL_PARAMETERS = {
    "temperature",
    "top_p",
    "top_k",
    "tools",
    "tool_choice",
    "response_format",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "reasoning",
    "reasoning_effort",
    "parallel_tool_calls",
    "stop",
}


class OpenRouterError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, body: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}


@dataclass
class Response:
    body: dict[str, Any]
    latency_ms: float
    ttft_ms: float | None = None
    generation_ms: float | None = None
    streamed: bool = False
    error: str | None = None


@dataclass
class PreparedRequest:
    endpoint: str
    payload: dict[str, Any]
    estimated_cost_usd: float
    input_token_bound: int
    pricing: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    reservation_usd: Decimal | None = field(default=None, repr=False, compare=False)


def _decimal(value: Any) -> Decimal:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("Missing or invalid price; unable to reserve a spending budget") from None
    if not number.is_finite() or number < 0:
        raise ValueError("Dynamic, negative or non-finite pricing cannot be bounded")
    return number


def _known_number(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def endpoint_for(kind: str, request: dict, override: str | None = None) -> str:
    endpoint = ENDPOINTS[kind]
    if kind == "image" and "messages" in request:
        endpoint = ENDPOINTS["chat"]
    if override:
        normalized = override if override.startswith("/api/") else "/api/v1/" + override.lstrip("/")
        if normalized not in ENDPOINTS.values():
            raise ValueError(f"Endpoint {override!r} is not an allowed OpenRouter adapter")
        endpoint = normalized
    return endpoint


class OpenRouterClient:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 60,
    ):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self._owns_client = http_client is None
        self.http = http_client or httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        self._models: list[dict] | None = None
        self._endpoints: dict[tuple[str, str], list[dict]] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        if self._owns_client:
            await self.http.aclose()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "X-OpenRouter-Title": "airoute"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    async def _get(self, path: str, params: dict | None = None) -> dict:
        try:
            result = await self.http.get(BASE + path, params=params, headers=self._headers())
            result.raise_for_status()
            data = result.json()
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            return data
        except (httpx.HTTPError, ValueError) as exc:
            raise OpenRouterError(
                f"OpenRouter catalog/usage lookup failed: {type(exc).__name__}"
            ) from None

    async def list_models(self, refresh: bool = False) -> list[dict]:
        if self._models is None or refresh:
            data = await self._get("/api/v1/models", {"output_modalities": "all"})
            values = data.get("data")
            if not isinstance(values, list):
                raise OpenRouterError("OpenRouter returned an invalid model catalog")
            self._models = [
                item
                for item in values
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            ]
        return list(self._models)

    async def model(self, model_id: str) -> dict:
        for model in await self.list_models():
            if model["id"] == model_id:
                return model
        matches = [
            item["id"]
            for item in await self.list_models()
            if item["id"].split("/", 1)[-1] == model_id
        ]
        hint = " Exact-name candidates: " + ", ".join(matches[:5]) + "." if matches else ""
        raise ValueError(
            f"Model {model_id!r} is not in the live OpenRouter catalog. Use an exact catalog ID; no replacement was selected."
            + hint
        )

    async def validate_model(
        self, kind: str, model_id: str, request: dict, *, reasoning_effort: str | None = None
    ) -> dict:
        model = await self.model(model_id)
        required = {
            "chat": "text",
            "image": "image",
            "decision": "decisions",
            "embedding": "embeddings",
            "rerank": "rerank",
        }[kind]
        if kind == "chat" and "image" in request.get("modalities", []):
            required = "image"
        if required not in set(model.get("architecture", {}).get("output_modalities", [])):
            raise ValueError(
                f"{model_id} does not advertise {required!r} output; choose a compatible model"
            )
        requested = set(request) & OPTIONAL_PARAMETERS
        if "reasoning_effort" in requested or reasoning_effort is not None:
            requested.discard("reasoning_effort")
            requested.add("reasoning")
        supported = model.get("supported_parameters")
        if isinstance(supported, list) and requested - set(supported):
            raise ValueError(
                f"{model_id} does not advertise requested parameters: {', '.join(sorted(requested - set(supported)))}"
            )
        return model

    async def endpoints(self, model_id: str, kind: str) -> list[dict]:
        key = model_id, kind
        if key not in self._endpoints:
            encoded = quote(model_id, safe="/")
            path = (
                f"/api/v1/images/models/{encoded}/endpoints"
                if kind == "image"
                else f"/api/v1/models/{encoded}/endpoints"
            )
            data = await self._get(path)
            contents = data.get("data", data)
            values = contents.get("endpoints", []) if isinstance(contents, dict) else []
            self._endpoints[key] = [item for item in values if isinstance(item, dict)]
        return self._endpoints[key]

    async def prepare(
        self,
        kind: str,
        model_id: str,
        request: dict,
        *,
        endpoint: str | None = None,
        max_output_tokens: int = 512,
        provider: str | None = None,
        reasoning_effort: str | None = None,
        stream: bool = True,
    ) -> PreparedRequest:
        model = await self.validate_model(
            kind, model_id, request, reasoning_effort=reasoning_effort
        )
        serialized = json.dumps(request, allow_nan=False)
        if len(serialized.encode()) > 16 * 1024 * 1024:
            raise ValueError("Request exceeds the 16 MiB experiment payload limit")
        payload = json.loads(serialized)
        payload.pop("model", None)
        payload.pop("stream", None)
        payload.pop("stream_options", None)
        if "reasoning_effort" in payload:
            reasoning = payload.get("reasoning", {})
            if not isinstance(reasoning, dict):
                raise ValueError("reasoning must be an object")
            payload["reasoning"] = {"effort": payload.pop("reasoning_effort"), **reasoning}
        for forbidden in [
            "api_key",
            "authorization",
            "headers",
            "base_url",
            "plugins",
            "models",
            "transforms",
            "preset",
        ]:
            if forbidden in payload:
                raise ValueError(
                    f"Request field {forbidden!r} is not supported in bounded isolated tests"
                )
        for tool in payload.get("tools", []):
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError(
                    "Only client function-tool declarations are supported; paid server tools are not isolated"
                )
        if isinstance(payload.get("provider"), dict) and payload["provider"].get("options"):
            raise ValueError(
                "Provider passthrough options need an explicit priced adapter before bounded execution"
            )
        output_types = set(model.get("architecture", {}).get("output_modalities", []))
        required = {
            "chat": "text",
            "image": "image",
            "decision": "decisions",
            "embedding": "embeddings",
            "rerank": "rerank",
        }[kind]
        if kind == "chat" and "image" in payload.get("modalities", []):
            required = "image"
        if required not in output_types:
            raise ValueError(
                f"{model_id} does not advertise {required!r} output; choose a compatible model"
            )
        target = endpoint_for(kind, payload, endpoint)
        warnings: list[str] = []
        is_text = target in {ENDPOINTS["chat"], ENDPOINTS["responses"]}
        if is_text:
            if payload.get("n", 1) != 1:
                raise ValueError(
                    "Text/Responses replay supports n=1 only; multiple choices need separate experiments"
                )
            if target == ENDPOINTS["responses"]:
                previous = payload.pop(
                    "max_tokens",
                    payload.pop(
                        "max_completion_tokens", payload.get("max_output_tokens", max_output_tokens)
                    ),
                )
                payload["max_output_tokens"] = min(
                    _positive_int(previous, "output limit"), max_output_tokens
                )
                payload.pop("max_completion_tokens", None)
            else:
                previous = payload.pop(
                    "max_completion_tokens",
                    payload.pop("max_output_tokens", payload.get("max_tokens", max_output_tokens)),
                )
                payload["max_tokens"] = min(
                    _positive_int(previous, "output limit"), max_output_tokens
                )
            reasoning = payload.get("reasoning", {})
            if reasoning_effort:
                if not isinstance(reasoning, dict):
                    raise ValueError("reasoning must be an object")
                reasoning = {**reasoning, "effort": reasoning_effort}
                reasoning.pop("max_tokens", None)
                payload["reasoning"] = reasoning
                payload.pop("reasoning_effort", None)
            if isinstance(reasoning, dict) and "max_tokens" in reasoning:
                limit = payload.get(
                    "max_tokens", payload.get("max_output_tokens", max_output_tokens)
                )
                reasoning["max_tokens"] = min(
                    _positive_int(reasoning["max_tokens"], "reasoning limit"), limit
                )
            # Responses uses non-streaming here; its different SSE protocol must not
            # silently produce Chat Completions-shaped telemetry.
            payload["stream"] = bool(stream and target == ENDPOINTS["chat"])
        if kind == "image" or required == "image":
            count = _positive_int(payload.get("n", 1), "image count")
            if count > 10:
                raise ValueError("Image count must be at most 10")
        available = await self.endpoints(
            model_id, "image" if target == ENDPOINTS["image"] else kind
        )
        if provider:
            needle = provider.casefold()
            available = [
                ep
                for ep in available
                if needle
                in {
                    str(ep.get(key, "")).casefold()
                    for key in ["provider_name", "provider_slug", "provider_tag", "tag", "name"]
                }
            ]
        supported_at_model = model.get("supported_parameters")
        if isinstance(supported_at_model, list):
            missing = sorted((set(payload) & OPTIONAL_PARAMETERS) - set(supported_at_model))
            if missing:
                raise ValueError(
                    f"{model_id} does not advertise requested parameters: {', '.join(missing)}"
                )
        if not available:
            raise ValueError(
                "No provider endpoint with inspectable pricing is available; cannot reserve test cost"
            )
        candidates: list[tuple[Decimal, dict, dict, int]] = []
        errors: list[str] = []
        for ep in available:
            try:
                _validate_endpoint(ep, payload)
                context_limit = ep.get("context_length") or model.get("context_length")
                output_limit = ep.get("max_completion_tokens") or model.get("top_provider", {}).get(
                    "max_completion_tokens"
                )
                if is_text:
                    output_limit = payload.get(
                        "max_tokens", payload.get("max_output_tokens", max_output_tokens)
                    )
                upper, pricing, input_bound = reserve_cost(
                    payload,
                    kind,
                    ep.get("pricing"),
                    max_output_tokens,
                    context_limit=context_limit,
                    output_limit=output_limit,
                )
                candidates.append((upper, ep, pricing, input_bound))
            except ValueError as exc:
                errors.append(str(exc))
        if not candidates:
            raise ValueError(
                "No endpoint can safely price this request: "
                + "; ".join(dict.fromkeys(errors))[:500]
            )
        # Pin the cheapest inspected compatible endpoint and disable fallback so
        # measured cache behavior and charged rates have a stable explanation.
        upper, chosen, pricing, bound = min(candidates, key=lambda item: item[0])
        tag = (
            chosen.get("provider_tag")
            or chosen.get("tag")
            or chosen.get("provider_slug")
            or chosen.get("provider_name")
        )
        if not isinstance(tag, str) or not tag:
            raise ValueError(
                "Endpoint has no provider identifier; cannot pin a controlled experiment"
            )
        existing_provider = payload.get("provider", {})
        if existing_provider and not isinstance(existing_provider, dict):
            raise ValueError("provider must be an object")
        payload["provider"] = {**existing_provider, "only": [tag], "allow_fallbacks": False}
        if is_text:
            payload["provider"]["require_parameters"] = True
        else:
            payload["provider"].pop("require_parameters", None)
        payload["model"] = model_id
        if required == "image" and target == ENDPOINTS["chat"]:
            payload["modalities"] = payload.get("modalities", ["image", "text"])
        pricing["provider"] = tag
        pricing["model"] = model_id
        warnings.append(
            "Cost reservation is conservative local accounting, not a provider-enforced billing ceiling."
        )
        return PreparedRequest(
            target, payload, float(upper), bound, pricing, warnings, reservation_usd=upper
        )

    async def send(self, prepared: PreparedRequest) -> Response:
        if not self.api_key:
            raise ValueError("Set OPENROUTER_API_KEY to execute live tests")
        start = time.monotonic()
        try:
            if prepared.payload.get("stream"):
                return await self._stream(prepared, start)
            result = await self.http.post(
                BASE + prepared.endpoint, headers=self._headers(), json=prepared.payload
            )
            elapsed = (time.monotonic() - start) * 1000
            try:
                body = result.json()
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}
            error = (
                None
                if result.is_success and "error" not in body
                else self._error_text(result.status_code, body)
            )
            return Response(body, elapsed, error=error)
        except httpx.HTTPError as exc:
            return Response(
                {},
                (time.monotonic() - start) * 1000,
                error=f"Transport {type(exc).__name__}; charge is unconfirmed",
            )

    async def _stream(self, prepared: PreparedRequest, start: float) -> Response:
        body: dict[str, Any] = {"choices": [{"message": {"role": "assistant", "content": ""}}]}
        message = body["choices"][0]["message"]
        first: float | None = None
        last: float | None = None
        error: str | None = None
        terminated = False
        calls: dict[int, dict] = {}
        try:
            async with self.http.stream(
                "POST", BASE + prepared.endpoint, headers=self._headers(), json=prepared.payload
            ) as response:
                if not response.is_success:
                    await response.aread()
                    try:
                        data = response.json()
                    except ValueError:
                        data = {}
                    return Response(
                        data if isinstance(data, dict) else {},
                        (time.monotonic() - start) * 1000,
                        error=self._error_text(response.status_code, data),
                    )
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    await response.aread()
                    try:
                        data = response.json()
                    except ValueError:
                        data = {}
                    if not isinstance(data, dict):
                        data = {}
                    return Response(
                        data,
                        (time.monotonic() - start) * 1000,
                        error=self._error_text(200, data) if "error" in data else None,
                    )
                data_lines: list[str] = []
                size = 0
                async for line in response.aiter_lines():
                    size += len(line)
                    if size > 64 * 1024 * 1024:
                        error = "Stream exceeded 64 MiB; request stopped and charge requires reconciliation"
                        break
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                        continue
                    if line or not data_lines:
                        continue
                    raw = "\n".join(data_lines)
                    data_lines = []
                    if raw == "[DONE]":
                        terminated = True
                        break
                    try:
                        item = json.loads(raw)
                    except ValueError:
                        error = "Malformed streaming event; charge requires reconciliation"
                        break
                    if not isinstance(item, dict):
                        continue
                    for key in ["id", "model", "provider", "usage", "openrouter_metadata"]:
                        if key in item:
                            body[key] = item[key]
                    if "error" in item:
                        error = self._error_text(200, item)
                        break
                    for choice in _objects(item.get("choices")):
                        delta = choice.get("delta", {})
                        if not isinstance(delta, dict):
                            continue
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            now = time.monotonic()
                            first = now if first is None else first
                            last = now
                            message["content"] += content
                        if delta.get("images"):
                            message.setdefault("images", []).extend(delta["images"])
                        for call in _objects(delta.get("tool_calls")):
                            index = call.get("index", 0)
                            if not isinstance(index, int):
                                continue
                            current = calls.setdefault(
                                index,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if call.get("id"):
                                current["id"] = call["id"]
                            function = call.get("function", {})
                            if isinstance(function, dict):
                                for key in ["name", "arguments"]:
                                    if isinstance(function.get(key), str):
                                        current["function"][key] += function[key]
                        if choice.get("finish_reason"):
                            terminated = True
                            body["choices"][0]["finish_reason"] = choice["finish_reason"]
        except httpx.HTTPError as exc:
            error = f"Streaming {type(exc).__name__}; partial result retained for billing reconciliation"
        if calls:
            message["tool_calls"] = list(calls.values())
        if not terminated and error is None:
            error = "Streaming response ended without a finish reason or DONE marker; partial output retained"
        return Response(
            body,
            (time.monotonic() - start) * 1000,
            (first - start) * 1000 if first else None,
            (last - first) * 1000 if first and last and last > first else None,
            True,
            error,
        )

    async def generation(self, generation_id: str) -> dict:
        data = await self._get("/api/v1/generation", {"id": generation_id})
        result = data.get("data", data)
        if not isinstance(result, dict):
            raise OpenRouterError("OpenRouter returned malformed generation metadata")
        return result

    def _error_text(self, status: int, body: Any) -> str:
        error = body.get("error", {}) if isinstance(body, dict) else {}
        detail = error.get("message", "Request failed") if isinstance(error, dict) else str(error)
        text = f"OpenRouter HTTP {status}: {detail}"
        if self.api_key:
            text = text.replace(self.api_key, "[redacted]")
        return re.sub(r"(?i)(bearer\s+\S+|sk-[a-z0-9_-]{12,})", "[redacted]", text)[:800]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_endpoint(endpoint: dict, payload: dict) -> None:
    supported = endpoint.get("supported_parameters")
    if isinstance(supported, list):
        missing = (set(payload) & OPTIONAL_PARAMETERS) - set(supported)
        if missing:
            raise ValueError("Provider does not support " + ", ".join(sorted(missing)))
    elif isinstance(supported, dict):
        image_options = {
            "resolution",
            "aspect_ratio",
            "quality",
            "n",
            "input_references",
            "output_format",
            "background",
            "output_compression",
            "seed",
        }
        missing = (set(payload) & image_options) - set(supported)
        if missing:
            raise ValueError("Provider does not support " + ", ".join(sorted(missing)))
        for key, value in payload.items():
            if key not in supported:
                continue
            descriptor = supported[key]
            if not isinstance(descriptor, dict):
                continue
            if descriptor.get("type") == "enum" and value not in descriptor.get("values", []):
                raise ValueError(f"Provider does not support {key}={value!r}")
            if descriptor.get("type") == "range":
                numeric = len(value) if isinstance(value, list) else value
                if (
                    isinstance(numeric, bool)
                    or not isinstance(numeric, (int, float))
                    or numeric < descriptor.get("min", numeric)
                    or numeric > descriptor.get("max", numeric)
                ):
                    raise ValueError(f"{key} is outside the provider's range")


def reserve_cost(
    payload: dict,
    kind: str,
    pricing: Any,
    max_output_tokens: int,
    *,
    context_limit: int | None = None,
    output_limit: int | None = None,
) -> tuple[Decimal, dict, int]:
    """Reserve uncached input + bounded output + applicable explicit price lines.

    Native input tokenization isn't available for every provider. UTF-8 byte
    length with framing headroom is deliberately conservative for text. Media
    input and opaque billable units require published per-unit pricing.
    """
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    bound = len(encoded) + 512
    count = _positive_int(payload.get("n", 1), "output count")
    if _contains_media(payload) or payload.get("input_references") or payload.get("images"):
        if not isinstance(context_limit, int) or context_limit < 1:
            if not isinstance(pricing, list):
                raise ValueError(
                    "Media input needs published context limits or per-image input pricing"
                )
        else:
            bound = max(bound, context_limit)
    if isinstance(pricing, list):
        if kind != "image":
            raise ValueError("This endpoint's billable price-line schema is not supported")
        if not pricing:
            raise ValueError("No image pricing lines available")
        total = Decimal(0)
        resolved_lines = []
        for line in pricing:
            price = _decimal(line.get("cost_usd"))
            unit, billable = line.get("unit"), line.get("billable", "")
            # Reserve every price tier rather than undercounting an uncertain one.
            if unit == "image" and billable == "output_image":
                units = count
            elif unit == "image" and billable in {"input_image", "input_reference"}:
                refs = payload.get("input_references", payload.get("images", []))
                units = len(refs) if isinstance(refs, list) else 1
            elif unit == "megapixel" and billable == "output_image":
                size = str(payload.get("size", ""))
                match = re.fullmatch(r"(\d+)x(\d+)", size)
                if not match:
                    raise ValueError("Megapixel pricing needs an explicit size such as 1024x1024")
                units = math.ceil(int(match[1]) * int(match[2]) / 1_000_000) * count
            elif unit == "token" and billable in {"input_token", "input_tokens", "prompt"}:
                units = bound
            elif unit == "token" and billable in {"output_token", "output_tokens", "completion"}:
                if not isinstance(output_limit, int) or output_limit < 1:
                    raise ValueError(
                        "Token-priced image output needs a published maximum completion size"
                    )
                units = output_limit * count
            elif price == 0:
                units = 0
            else:
                raise ValueError(
                    f"Cannot bound image price line {billable}/{unit}; select a provider with per-image pricing"
                )
            total += price * units
            resolved_lines.append({**line, "reserved_units": units})
        return (
            total,
            {
                "lines": resolved_lines,
                "source": "live endpoint pricing",
                "input_token_method": "UTF-8 bytes + 512 framing allowance",
            },
            bound,
        )
    if not isinstance(pricing, dict):
        raise ValueError("No inspectable endpoint prices")
    prompt = _decimal(pricing.get("prompt", pricing.get("input")))
    output = _decimal(
        pricing.get(
            "completion",
            pricing.get("output", 0 if kind in {"embedding", "decision", "rerank"} else None),
        )
    )
    request_fee = _decimal(pricing.get("request", 0))
    cache_write = _decimal(pricing.get("input_cache_write", prompt))
    input_rate = max(prompt, cache_write)
    # Two times output allowance reserves providers where reasoning accounting
    # is separate; actual cost always comes from reported charges.
    if kind == "image" or "image" in payload.get("modalities", []):
        if not isinstance(output_limit, int) or output_limit < 1:
            raise ValueError("Token-priced image output needs a published maximum completion size")
        output_bound = output_limit * count * 2
    elif kind == "chat":
        output_bound = max_output_tokens * 2
    elif kind in {"decision", "rerank"}:
        output_bound = max(bound * 2, output_limit or 0)
    else:
        output_bound = 0
    image_fee = _decimal(pricing.get("image", 0))
    image_count = max(
        count if kind == "image" or "image" in payload.get("modalities", []) else 0,
        _media_count(payload),
    )
    for key, value in pricing.items():
        if (
            key
            not in {
                "prompt",
                "input",
                "completion",
                "output",
                "request",
                "input_cache_write",
                "input_cache_read",
                "discount",
                "internal_reasoning",
                "image",
            }
            and _decimal(value) != 0
        ):
            raise ValueError(f"Cannot bound additional price component {key!r}")
    if pricing.get("internal_reasoning") is not None:
        output = max(output, _decimal(pricing["internal_reasoning"]))
    total = input_rate * bound + output * output_bound + request_fee + image_fee * image_count
    return (
        total,
        {
            **pricing,
            "source": "live endpoint pricing",
            "input_token_method": "UTF-8 bytes + 512 framing allowance",
            "reserved_output_tokens": output_bound,
        },
        bound,
    )


def _contains_media(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("type") in {"image_url", "input_image", "input_audio", "video_url", "file"}:
            return True
        return any(_contains_media(v) for v in value.values())
    return isinstance(value, list) and any(_contains_media(v) for v in value)


def _media_count(value: Any) -> int:
    if isinstance(value, dict):
        if value.get("type") in {"image_url", "input_image", "input_audio", "video_url", "file"}:
            return 1
        return sum(_media_count(v) for v in value.values())
    return sum(_media_count(v) for v in value) if isinstance(value, list) else 0


def _objects(value: Any) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []
