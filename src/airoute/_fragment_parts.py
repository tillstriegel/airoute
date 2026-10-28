"""Bounded string syntax for source-only helper fragments, never request values."""

from airoute._source import normalize_unicode, placeholder, redact

MAX_TEXT = 200_000


def render_parts(parts, arguments=None):
    """Parameter records come from syntax; token-shaped literal text is never substituted."""
    arguments = arguments or {}
    chunks = []
    literal_chunks = []
    literals = 0
    remaining = MAX_TEXT
    bounded = False
    pending = list(reversed(parts[:4096]))
    steps = 4096
    while pending and steps:
        steps -= 1
        part = pending.pop()
        if isinstance(part, str):
            text, _ = normalize_unicode(redact(part))
            known = True
        elif "parameter" in part and part["parameter"] in arguments:
            pending.extend(reversed(arguments[part["parameter"]]))
            continue
        else:
            text = placeholder("source_" + redact(str(part.get("hole", part.get("parameter", part.get("binding", part.get("call", "unknown"))))))[:80])
            known = False
        truncated = len(text) > remaining or len(text) == remaining and pending
        if truncated:
            bounded = True
            marker = placeholder("source_text_bound")
            prefix_limit = MAX_TEXT - len(marker)
            used = MAX_TEXT - remaining
            while chunks and used > prefix_limit:
                # Keep opaque holes whole; the final bound marker replaces them.
                remove = min(used - prefix_limit, len(chunks[-1])) if literal_chunks[-1] else len(chunks[-1])
                chunks[-1] = chunks[-1][:-remove]
                literals -= min(remove, literal_chunks[-1])
                literal_chunks[-1] = max(0, literal_chunks[-1] - remove)
                used -= remove
                if not chunks[-1]:
                    chunks.pop()
                    literal_chunks.pop()
            retained = text[:max(0, prefix_limit - used)] if known else ""
            known_chars = len(retained)
            text = retained + marker
            remaining = MAX_TEXT - used
        else:
            known_chars = len(text) if known else 0
        chunks.append(text)
        literal_chunks.append(known_chars)
        literals += known_chars
        remaining -= len(text)
        if truncated or remaining <= 0:
            bounded |= bool(pending)
            break
    bounded |= bool(pending) or len(parts) > 4096
    return "".join(chunks), literals, bounded


def bind_parts(parts, arguments):
    result = []
    for part in parts[:4096]:
        if isinstance(part, dict) and "parameter" in part:
            result.extend(arguments.get(part["parameter"], [part]))
        else:
            result.append(part)
        if len(result) > 4096:
            return [{"hole": "parts_bound"}]
    return result
