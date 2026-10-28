"""Source-only regressions for boundaries and route-scoped request inputs."""

from airoute.scanner import scan_project
from airoute.planner import build_recipe
import pytest
import httpx


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Static analysis attempted network access")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny)


def put(root, name, source):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def test_local_embedding_and_decision_helpers_are_not_requests(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def helper(model, embeddings, decisions):
    embeddings.get(model)
    embeddings.move_to_end(model)
    embeddings.popitem()
    return request_passage_decisions(decisions.get(model))
def request_passage_decisions(value):
    return value
""",
    )
    assert scan_project(tmp_path, use_cache=False).routes == []


def test_real_sdk_and_http_boundaries_are_retained(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def run():
    client.embeddings.create(model="embed/a", input="text")
    requests.post("https://openrouter.ai/api/v1/decisions", json={"model":"decision/a", "input":"text"})
    get_client().chat.completions.create(model="chat/a", messages=[], max_tokens=16)
""",
    )
    calls = scan_project(tmp_path, use_cache=False).routes[0].calls
    assert [call.kind for call in calls] == ["embedding", "decision", "chat"]


def test_imported_mapping_default_and_wrapper_control_are_scoped(tmp_path):
    put(
        tmp_path,
        "config.py",
        'MODELS = {"fast": "vendor/small", "deep": "vendor/large"}\nCAP = 128\n',
    )
    put(
        tmp_path,
        "provider.py",
        """
from config import CAP
def send(model, text):
    return client.chat.completions.create(model=model, messages=[{"role":"user", "content":text}], max_tokens=CAP)
""",
    )
    put(
        tmp_path,
        "app.py",
        """
from config import MODELS
from provider import send
def route():
    data = request.get_json()
    choice = data.get("model", "fast")
    model = MODELS.get(choice, "vendor/small")
    return send(model, data.get("prompt"))
def fixed():
    return send("vendor/helper", "label")
def disconnected(model):
    unused = request.get_json().get("model")
    return send(model, "text")
""",
    )
    routes = {route.name: route for route in scan_project(tmp_path, use_cache=False).routes}
    call = routes["route"].calls[0]
    field = next(item for item in call.inputs if item.field == "model")
    assert field.origin == "request"
    assert field.input_keys == ["model"]
    assert field.completeness == "finite"
    assert {option.value for option in field.options} == {"vendor/small", "vendor/large"}
    assert field.default == "vendor/small"
    assert {source.file for source in field.sources} >= {"app.py", "config.py", "provider.py"}
    assert call.parameters["max_tokens"] == 128
    assert call.model is None  # Alternatives do not choose an executable baseline.
    assert call.unresolved
    fixed = next(item for item in routes["fixed"].calls[0].inputs if item.field == "model")
    assert fixed.origin == "literal"
    assert not fixed.input_keys
    disconnected = next(
        item for item in routes["disconnected"].calls[0].inputs if item.field == "model"
    )
    assert disconnected.origin == "unresolved"
    assert not disconnected.input_keys


def test_dynamic_payload_does_not_prove_absent_output_limit(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def send(options):
    return client.chat.completions.create(**options)
""",
    )
    route = scan_project(tmp_path, use_cache=False).routes[0]
    assert "output.unbounded" not in {item.rule_id for item in route.findings}


def test_payload_updates_and_conditional_choices_remain_possible(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def route():
    data = request.get_json()
    payload = {"model": data.get("model", "vendor/default"), "messages": []}
    if data.get("deep"):
        payload["model"] = "vendor/deep"
    payload.update({"max_tokens": 96})
    return client.chat.completions.create(**payload)
""",
    )
    call = scan_project(tmp_path, use_cache=False).routes[0].calls[0]
    field = next(item for item in call.inputs if item.field == "model")
    assert field.origin == "request"
    assert field.completeness == "freeform"
    assert field.input_keys == ["model"]
    assert any(option.value == "vendor/deep" and option.conditions for option in field.options)
    assert call.parameters["max_tokens"] == 96
    assert call.model is None


def test_local_objects_closures_reexports_and_yield_keep_request_fields(tmp_path):
    put(tmp_path, "package/__init__.py", "from .worker import stream\n")
    put(
        tmp_path,
        "package/worker.py",
        """
from dataclasses import dataclass
@dataclass
class Settings:
    model: str
    max_tokens: int = 128
class Session:
    def __init__(self, settings):
        self.settings = settings
    def send(self, text):
        def create():
            return client.chat.completions.create(model=self.settings.model, messages=[{"role":"user", "content":text}], max_tokens=self.settings.max_tokens)
        return create()
def core(settings, text):
    session = Session(settings)
    yield session.send(text)
def stream(model, text):
    settings = Settings(model=model)
    yield from core(settings, text)
""",
    )
    put(
        tmp_path,
        "app.py",
        """
from package import stream
def route():
    data = request.get_json()
    return stream(data.get("model"), data.get("prompt"))
""",
    )
    route = next(r for r in scan_project(tmp_path, use_cache=False).routes if r.name == "route")
    assert len(route.calls) == 1
    call = route.calls[0]
    assert call.parameters["max_tokens"] == 128
    field = next(item for item in call.inputs if item.field == "model")
    assert field.origin == "request"
    assert field.input_keys == ["model"]


def test_sdk_callback_is_a_boundary_only_when_locally_invoked(tmp_path):
    put(
        tmp_path,
        "observe.py",
        """
def observe(call, **kwargs):
    return invoke(call, **kwargs)
def invoke(fn, **kwargs):
    return fn(**kwargs)
""",
    )
    put(
        tmp_path,
        "app.py",
        """
from observe import observe
def route():
    return observe(client.embeddings.create, model="embed/fixed", input="text")
def unused():
    callback = client.embeddings.create
    return "nothing"
def unrelated():
    return observe(local_helper, model="not-an-ai-call")
""",
    )
    scan = scan_project(tmp_path, use_cache=False)
    assert [r.name for r in scan.routes] == ["route"]
    assert scan.routes[0].calls[0].kind == "embedding"
    assert scan.routes[0].calls[0].model == "embed/fixed"


def test_json_path_with_open_is_source_only_and_invalidates_cache(tmp_path):
    put(tmp_path, "choices.json", '{"fast":"vendor/one","deep":"vendor/two"}')
    put(
        tmp_path,
        "config.py",
        """
import json
from pathlib import Path
PATH = Path(__file__).resolve().parent / "choices.json"
def load():
    with PATH.open() as handle:
        value = json.load(handle)
    return value
""",
    )
    put(
        tmp_path,
        "app.py",
        """
from config import load
def route():
    model = load().get(request.get_json().get("model"), "vendor/one")
    return client.chat.completions.create(model=model, messages=[], max_tokens=32)
""",
    )
    first = scan_project(tmp_path)
    field = next(i for i in first.routes[0].calls[0].inputs if i.field == "model")
    assert {i.value for i in field.options} == {"vendor/one", "vendor/two"}
    assert "choices.json" in {ref.file for ref in field.sources}
    put(tmp_path, "choices.json", '{"fast":"vendor/new"}')
    changed = scan_project(tmp_path)
    field = next(i for i in changed.routes[0].calls[0].inputs if i.field == "model")
    assert {i.value for i in field.options} == {"vendor/one", "vendor/new"}
    assert first.fingerprint != changed.fingerprint


def test_branch_options_do_not_authorize_a_replay_fixture(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
def route(flag):
    cap = 32 if flag else 64
    return client.chat.completions.create(model="vendor/fixed", messages=[], max_tokens=cap)
""",
    )
    scan = scan_project(tmp_path, use_cache=False)
    call = scan.routes[0].calls[0]
    field = next(item for item in call.inputs if item.field == "max_tokens")
    assert field.completeness == "finite"
    assert {option.value for option in field.options} == {32, 64}
    assert any("max_tokens" in gap for gap in build_recipe(scan.routes[0], scan).unresolved)


def test_normalized_request_control_stays_known_and_mapping_includes_none(tmp_path):
    put(
        tmp_path,
        "app.py",
        """
MODELS = {"fast":"vendor/one"}
def normalized():
    model = str(request.get_json().get("model") or "").strip().lower()
    return client.chat.completions.create(model=model, messages=[], max_tokens=32)
def mapped():
    model = MODELS.get(request.get_json().get("model"))
    return client.chat.completions.create(model=model, messages=[], max_tokens=32)
""",
    )
    routes = {r.name: r for r in scan_project(tmp_path, use_cache=False).routes}
    normalized = next(i for i in routes["normalized"].calls[0].inputs if i.field == "model")
    assert normalized.origin == "request"
    assert normalized.input_keys == ["model"]
    assert normalized.completeness == "unknown"
    assert "model.unresolved" not in {f.rule_id for f in routes["normalized"].findings}
    mapped = next(i for i in routes["mapped"].calls[0].inputs if i.field == "model")
    assert {option.value for option in mapped.options} == {"vendor/one", None}


def test_bounded_fanout_and_cycles_keep_every_boundary_in_inventory(tmp_path):
    import time

    for index in range(150):
        imports = "\n".join(f"from m{other} import CAP as C{other}" for other in range(150))
        put(
            tmp_path,
            f"m{index}.py",
            imports
            + f'\nCAP = {index}\ndef send():\n return client.chat.completions.create(model="vendor/{index}", messages=[], max_tokens=C0)\n',
        )
    put(
        tmp_path,
        "cycle.py",
        """
def a():
    b()
    return client.embeddings.create(model="vendor/embed", input="text")
def b():
    return a()
""",
    )
    put(tmp_path, "fanout.py", "from m0 import send\ndef route():\n" + " send()\n" * 600)
    started = time.perf_counter()
    scan = scan_project(tmp_path, use_cache=False)
    assert time.perf_counter() - started < 10
    assert scan.coverage["discovered_ai_calls"] == 151
    assert scan.coverage["bounded_routes"] > 0
    assert all(len(route.calls) <= 256 for route in scan.routes)
    assert any("Recursive" in gap for route in scan.routes for gap in route.unresolved)
