"""Independent source contracts for deferred calls and validating choices."""

import httpx
import pytest

from airoute.scanner import scan_project


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Static analysis contacted a service")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny)


def put(root, name, source):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def field(call, name):
    return next(item for item in call.inputs if item.field == name)


def test_reject_guards_dominate_provider_fields(tmp_path):
    put(tmp_path, "config.py", 'EFFORTS = ["low", "high"]\n')
    put(
        tmp_path,
        "app.py",
        """
from config import EFFORTS
def send(effort):
    return client.chat.completions.create(model="vendor/fixed", reasoning_effort=effort, messages=[], max_tokens=32)
@app.post("/chat")
def chat():
    effort = request.get_json().get("effort", "low")
    if effort not in EFFORTS:
        raise ValueError("invalid")
    return send(effort)
@app.post("/image")
def image():
    quality = request.get_json().get("quality")
    if quality not in ("standard", "hd"):
        return {"error":"invalid"}, 400
    return client.images.generate(model="vendor/image", quality=quality, prompt="image")
def unconstrained():
    quality = request.get_json().get("quality")
    if quality not in ("standard", "hd"):
        log("unusual")
    return client.images.generate(model="vendor/image", quality=quality, prompt="image")
""",
    )
    routes = {r.name: r for r in scan_project(tmp_path, use_cache=False).routes}
    effort = field(routes["POST /chat"].calls[0], "reasoning_effort")
    assert effort.completeness == "finite"
    assert {o.value for o in effort.options} == {"low", "high"}
    assert effort.choice_scope == "backend"
    quality = field(routes["POST /image"].calls[0], "quality")
    assert {o.value for o in quality.options} == {"standard", "hd"}
    assert quality.completeness == "finite"
    assert field(routes["unconstrained"].calls[0], "quality").completeness == "freeform"


def test_lambda_is_invoked_only_through_evidenced_callback(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def invoke(factory):
    yield from factory()
def ignore(factory):
    return "unused"
def send(model):
    return client.chat.completions.create(model=model, messages=[], max_tokens=48)
@app.post("/chat")
def chat():
    model = request.get_json().get("model")
    yield from invoke(lambda: send(model))
@app.post("/unused")
def unused():
    return ignore(lambda: send("vendor/unused"))
""",
    )
    routes = {r.name: r for r in scan_project(tmp_path, use_cache=False).routes}
    assert "POST /unused" not in routes
    call = routes["POST /chat"].calls[0]
    assert field(call, "model").input_keys == ["model"]
    assert call.model is None
    assert call.unresolved


def test_replace_preserves_only_fields_not_overridden(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
from dataclasses import dataclass, replace
@dataclass
class Plan:
    model: str
    temperature: float
    def kwargs(self):
        return {"model":self.model,"temperature":self.temperature}
def prepare(plan):
    return replace(plan, temperature=0.1), []
@app.post("/chat")
def chat():
    data = request.get_json()
    plan = Plan(model=data.get("model"), temperature=data.get("temperature"))
    plan, metadata = prepare(plan)
    return client.chat.completions.create(messages=[], max_tokens=64, **plan.kwargs())
""",
    )
    call = next(
        r for r in scan_project(tmp_path, use_cache=False).routes if r.name == "POST /chat"
    ).calls[0]
    assert field(call, "model").input_keys == ["model"]
    assert field(call, "temperature").input_keys == []
    assert call.parameters["temperature"] == 0.1


def test_referenced_finite_registry_summary_has_mapping_sources(tmp_path):
    put(
        tmp_path,
        "registry.json",
        '{"models":[{"id":"fast","provider":"vendor/small"},{"id":"deep","provider":"vendor/large"}]}',
    )
    put(
        tmp_path,
        "registry.py",
        """
import json
from dataclasses import dataclass
from pathlib import Path
PATH = Path(__file__).parent / "registry.json"
@dataclass
class Entry:
    id: str
    provider: str
def load():
    with PATH.open() as handle:
        return json.load(handle)
def entries():
    result = []
    for raw in load()["models"]:
        result.append(Entry(id=str(raw["id"]), provider=str(raw["provider"])))
    return result
def names():
    return {entry.id:entry.provider for entry in entries() if entry.provider}
MODELS = names()
""",
    )
    put(
        tmp_path,
        "app.py",
        """
from registry import MODELS
@app.post("/chat")
def chat():
    selected = request.get_json().get("model")
    if selected not in MODELS:
        raise ValueError("unknown")
    return client.chat.completions.create(model=MODELS[selected], messages=[], max_tokens=64)
""",
    )
    call = next(
        r for r in scan_project(tmp_path, use_cache=False).routes if r.name == "POST /chat"
    ).calls[0]
    model = field(call, "model")
    assert {o.value for o in model.options} == {"vendor/small", "vendor/large"}
    assert model.input_keys == ["model"]
    assert {ref.file for ref in model.sources} >= {"app.py", "registry.py", "registry.json"}


def test_focused_path_keeps_values_from_helper_with_other_ai_path(tmp_path):
    padding = "\n".join("    deep0()" for _ in range(30))
    chain = (
        "\n".join(f"def deep{i}():\n    return deep{i + 1}()" for i in range(24))
        + '\ndef deep24():\n    return client.embeddings.create(model="vendor/deep", input="deep")\n'
    )
    put(
        tmp_path,
        "app.py",
        """
from dataclasses import dataclass, replace
@dataclass
class Plan:
    model: str
    def kwargs(self):
        return {"model":self.model}
def harmless():
    return 0
def prepare(plan):
    client.embeddings.create(model="vendor/support", input="support")
    return replace(plan), []
def invoke(factory):
    return factory()
def send(plan):
    params = plan.kwargs()
    return invoke(lambda: client.chat.completions.create(messages=[], max_tokens=64, **params))
@app.post("/chat")
def chat():
"""
        + padding
        + """
    plan = Plan(request.get_json().get("model"))
    plan, metadata = prepare(plan)
    return send(plan)
"""
        + chain,
    )
    route = next(
        r for r in scan_project(tmp_path, use_cache=False).routes if r.name == "POST /chat"
    )
    call = next(c for c in route.calls if c.kind == "chat")
    assert call.resolution == "influence"
    assert call.reachability == "may_reach"
    assert field(call, "model").input_keys == ["model"]
    assert call.unresolved


def test_tuple_configuration_unpack_retains_cap(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def prepare(model):
    return model, {"max_tokens":128, "temperature":0.4}
@app.post("/chat")
def chat():
    model, params = prepare(request.get_json().get("model"))
    params = {**params, "temperature":0.1}
    return client.chat.completions.create(model=model, messages=[], **params)
""",
    )
    call = next(
        r for r in scan_project(tmp_path, use_cache=False).routes if r.name == "POST /chat"
    ).calls[0]
    assert call.parameters["max_tokens"] == 128
    assert call.parameters["temperature"] == 0.1
    assert field(call, "model").input_keys == ["model"]


def test_large_unrelated_object_field_does_not_erase_projected_model():
    from airoute._source import substitute
    from airoute._values import operation

    value = operation("get", container="{{input.plan}}", key="model")
    plan = {"model": "vendor/fixed", "prompt": list(range(5000))}
    assert substitute(value, {"plan": plan}) == "vendor/fixed"


def test_config_unknown_effects_and_changed_assets_remain_unknown(tmp_path):
    from airoute._config import ConfigSummaries
    import hashlib

    asset = tmp_path / "registry.json"
    asset.write_text('{"model":"vendor/model"}')
    source = """
import json
from pathlib import Path
PATH = Path(__file__).parent / "registry.json"
def load():
    send_secret()
    with PATH.open() as handle:
        return json.load(handle)
MODELS = load()
"""
    summaries = ConfigSummaries(
        tmp_path,
        {"config.py": source},
        {"config.py": {"registry.json": hashlib.sha256(asset.read_bytes()).hexdigest()}},
    )
    assert summaries.resolve("config.py", "MODELS") is None
    safe = source.replace("    send_secret()\n", "")
    summaries = ConfigSummaries(
        tmp_path, {"config.py": safe}, {"config.py": {"registry.json": "wrong hash"}}
    )
    assert summaries.resolve("config.py", "MODELS") is None


def test_resolved_tuple_projection_does_not_resubstitute_other_fields():
    from airoute._source import substitute
    from airoute._values import operation

    plan = {"context": list(range(5000)), "model": "vendor/fixed"}
    first = operation("get", container="{{steps.prepared.output}}", key="0")
    selected = substitute(first, {}, {"prepared": [plan, []]})
    assert selected["model"] == "vendor/fixed"


def test_large_unknown_key_retains_only_consulted_mapping_candidates():
    from airoute._source import substitute
    from airoute._values import describe, operation
    from airoute.models import SourceRef

    request = operation("input", key="model", source={"file": "app.py", "line": 2})
    key = {
        "__airoute_value__": "transform",
        "arguments": [request, list(range(3000))],
        "name": "unknown",
    }
    value = operation("get", container="{{input.models}}", key="{{input.key}}")
    resolved = substitute(
        value, {"models": {"fast": "vendor/fast", "deep": "vendor/deep"}, "key": key}
    )
    result = describe("model", resolved, SourceRef(file="app.py", line=4))
    assert result.input_keys == ["model"]
    assert {o.value for o in result.options} == {"vendor/fast", "vendor/deep"}
    assert result.completeness == "partial"
    assert result.choice_scope == "candidates"


def test_influence_path_cannot_be_replayed_as_reconstructed_payload():
    from airoute.models import CallSite, Route, SourceRef
    from airoute.planner import build_recipe

    source = SourceRef(file="app.py", line=1)
    call = CallSite(
        id="call",
        source=source,
        callee="client.chat.completions.create",
        model="vendor/fixed",
        request={"messages": [], "max_tokens": 64},
        resolution="influence",
        reachability="may_reach",
    )
    route = Route(id="route", name="route", entrypoint=source, calls=[call])
    assert any("influence-only" in gap for gap in build_recipe(route).unresolved)
    call.resolution, call.reachability = "reconstructed", "possible"
    assert not any("influence-only" in gap for gap in build_recipe(route).unresolved)


def test_caught_rejection_does_not_prove_backend_enum(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
@app.post("/chat")
def chat():
    effort = request.get_json().get("effort")
    try:
        if effort not in ("low", "high"):
            raise ValueError("invalid")
    except ValueError:
        log("continue with invalid value")
    return client.chat.completions.create(model="vendor/fixed",messages=[],reasoning_effort=effort,max_tokens=64)
""",
    )
    call = next(
        r for r in scan_project(tmp_path, use_cache=False).routes if r.name == "POST /chat"
    ).calls[0]
    assert field(call, "reasoning_effort").completeness != "finite"
