"""Small, non-executing utilities shared by source-language frontends."""

from __future__ import annotations

import hashlib
import re
from typing import Any

TOKEN = re.compile(r"\{\{(input\.[^{}]+|steps\.[^{}]+)\}\}")
SECRET = re.compile(
    r"(?:sk-(?:or-v1-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})"
)


SURROGATE_PAIR = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")
SURROGATE = re.compile(r"[\ud800-\udfff]")
UNICODE_KEY_COLLISION = "{{input.unicode_key_collision}}"


def combine_surrogate_pairs(value: str) -> str:
    """Combine valid UTF-16 pairs without changing lone code units."""
    return SURROGATE_PAIR.sub(
        lambda match: chr(
            0x10000
            + ((ord(match[0][0]) - 0xD800) << 10)
            + ord(match[0][1]) - 0xDC00
        ),
        value,
    )


def normalize_unicode(value: Any) -> tuple[Any, bool]:
    """Combine UTF-16 pairs and visibly escape unpaired units in parsed data."""
    unpaired = False

    def visit(item: Any) -> Any:
        nonlocal unpaired
        if isinstance(item, str):
            item = combine_surrogate_pairs(item)
            if SURROGATE.search(item):
                unpaired = True
                item = SURROGATE.sub(lambda match: f"\\u{ord(match[0]):04x}", item)
            return item
        if isinstance(item, list):
            return [visit(child) for child in item]
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                normalized_key = visit(key)
                normalized_child = visit(child)
                # Distinct keys can become identical after lossy escaping.
                # Keep the visible key, but never guess which value to replay.
                result[normalized_key] = (
                    UNICODE_KEY_COLLISION if normalized_key in result else normalized_child
                )
            return result
        return item

    return visit(value), unpaired


def stable_id(*values: Any, prefix: str = "call") -> str:
    digest = hashlib.sha256("|".join(map(str, values)).encode()).hexdigest()[:10]
    return f"{prefix}_{digest}"


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return SECRET.sub("[REDACTED_CREDENTIAL]", value)
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED_CREDENTIAL]"
                if key.lower()
                in {"api_key", "apikey", "authorization", "access_token", "secret_key"}
                else redact(item)
            )
            for key, item in value.items()
        }
    return value


def placeholder(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", name).strip("_") or "value"
    return "{{input." + clean + "}}"


def is_dynamic(value: Any) -> bool:
    if isinstance(value, str):
        return bool(TOKEN.search(value))
    if isinstance(value, dict):
        return any(is_dynamic(v) for v in value.values())
    if isinstance(value, list):
        return any(is_dynamic(v) for v in value)
    return False


def substitute(value: Any, bindings: dict[str, Any], outputs: dict[str, Any] | None = None) -> Any:
    """Substitute symbolic arguments without eval, preserving exact typed values."""
    outputs = outputs or {}
    if isinstance(value, list):
        return [substitute(x, bindings, outputs) for x in value]
    if isinstance(value, dict):
        return {k: substitute(v, bindings, outputs) for k, v in value.items()}
    if not isinstance(value, str):
        return value

    def lookup(token: str) -> Any:
        if token.startswith("input."):
            name = token[6:]
            if name in bindings:
                return bindings[name]
            parts = name.split(".")
            current: Any = bindings
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
                    current = current[int(part)]
                else:
                    return "{{" + token + "}}"
            return current
        parts = token.split(".")
        if len(parts) > 2 and parts[1] in outputs:
            return outputs[parts[1]]
        return "{{" + token + "}}"

    match = TOKEN.fullmatch(value)
    if match:
        return lookup(match.group(1))

    def replacement(m: re.Match[str]) -> str:
        resolved = lookup(m.group(1))
        return resolved if isinstance(resolved, str) else str(resolved)

    return TOKEN.sub(replacement, value)


def sink_kind(callee: str, request: dict[str, Any], url: str = "") -> tuple[str, str] | None:
    """Recognize explicit SDK/HTTP AI interfaces, avoiding generic .invoke guesses."""
    name = callee.lower()
    endpoint = str(url).lower()
    if any(
        name.endswith(x) for x in [".images.generate", ".images.edit", ".images.create_variation"]
    ) or any(x in endpoint for x in ["/images", "/image/generation"]):
        return "image", "openai-compatible"
    if "decisions" in name or "/decisions" in endpoint:
        return "decision", "openrouter"
    if "embeddings" in name or "/embeddings" in endpoint or name.endswith(".embedcontent"):
        return "embedding", "openai-compatible"
    if name.endswith(".rerank") or "/rerank" in endpoint:
        return "rerank", "unknown"
    if any(
        x in name
        for x in [
            "chat.completions.create",
            "chat.completions.parse",
            "chat.completions.stream",
            "responses.create",
            "responses.parse",
            "responses.stream",
            "chatcompletion.create",
        ]
    ):
        return "chat", "openai-compatible"
    if (name.endswith(".messages.create") or name.endswith(".messages.stream")) and any(
        key in request
        for key in ["model", "messages", "system", "__dynamic_kwargs__", "__dynamic_unpack__"]
    ):
        return "chat", "anthropic"
    if (
        name.endswith(".generate_content")
        or name.endswith(".generatecontent")
        or name.endswith(".generate_content_stream")
    ):
        return "chat", "google"
    if name in {"generatetext", "streamtext", "generateobject", "streamobject"}:
        return "chat", "vercel-ai"
    if name in {"generateimage", "experimental_generateimage"}:
        return "image", "vercel-ai"
    if name.endswith((".post", ".stream")) or name in {"fetch", "axios"}:
        known_host = any(
            re.match(r"^https?://" + re.escape(host) + r"(?=[:/{]|$)", endpoint)
            for host in [
                "openrouter.ai",
                "api.openai.com",
                "api.anthropic.com",
                "generativelanguage.googleapis.com",
                "api.deepseek.com",
                "api.mistral.ai",
                "api.groq.com",
            ]
        )
        known_endpoint = any(
            x in endpoint
            for x in ["/chat/completions", "/responses", "/messages", ":generatecontent"]
        )
        provider = "openrouter" if "openrouter.ai" in endpoint else "http"
        if known_endpoint:
            if (
                known_host
                or "messages" in request
                or "input" in request
                or "contents" in request
                or "prompt" in request
            ):
                return "chat", provider
        if known_host:
            # A known AI service boundary remains visible even when a wrapper
            # supplies its endpoint and JSON body dynamically. Its modality
            # must not be guessed from the host alone.
            return "other", provider
    return None


def prompt_parts(request: dict[str, Any], source: Any) -> list[Any]:
    from airoute.models import PromptPart

    prompts: list[PromptPart] = []

    def add(role: str, content: Any) -> None:
        if isinstance(content, str):
            prompts.append(
                PromptPart(
                    role=role,
                    template=content,
                    variables=sorted(set(TOKEN.findall(content))),
                    source=source,
                    is_static=not is_dynamic(content),
                )
            )
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text", block.get("content"))
                    if isinstance(text, str):
                        add(role, text)

    messages = request.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                add(str(message.get("role", "user")), message.get("content"))
    elif isinstance(messages, str):
        add("conversation", messages)
    for key, role in [
        ("system", "system"),
        ("instructions", "system"),
        ("prompt", "user"),
        ("input", "user"),
        ("contents", "user"),
    ]:
        if key in request:
            add(role, request[key])
    return prompts
