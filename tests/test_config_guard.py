"""Imported source callables remain distinct from mutable configuration data."""

import httpx
import pytest

from airoute._config import ConfigSummaries
from airoute.scanner import scan_project


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("No network is authorized")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny)


def test_imported_builder_keeps_finite_mapping_and_source_references(tmp_path):
    sources = {
        "registry.py": """def build():
    return {"fast":"vendor/small","deep":"vendor/large"}
""",
        "app.py": """from registry import build as load_models
MODELS=load_models()
def route():
    model=request.get_json().get("model", "fast")
    return client.chat.completions.create(model=MODELS.get(model,"vendor/small"),messages=[],max_tokens=32)
""",
    }
    for name, source in sources.items():
        (tmp_path / name).write_text(source)
    summaries = ConfigSummaries(tmp_path, sources, {})
    summary = summaries.resolve("app.py", "MODELS")
    assert summary is not None
    assert summary["value"] == {"fast": "vendor/small", "deep": "vendor/large"}
    assert {ref["file"] for ref in summary["references"]} == {"registry.py"}
    assert summaries.immutable("app.py", "load_models")
    # A callable is not a serializable configuration literal.
    assert summaries.resolve("app.py", "load_models") is None
    assert summaries.immutable("app.py", "load_models")
    scan = scan_project(tmp_path, use_cache=False)
    call = next(route for route in scan.routes if route.name == "route").calls[0]
    model = next(field for field in call.inputs if field.field == "model")
    assert model.input_keys == ["model"]
    assert model.completeness == "finite"
    assert {option.value for option in model.options} == {"vendor/small", "vendor/large"}
    assert any(ref.file == "registry.py" for ref in model.sources)


@pytest.mark.parametrize(
    "expression",
    [
        '("ref", "registry.py", "build")',
        '["ref", "registry.py", "build"]',
        'tuple(["ref", "registry.py", "build"])',
        '{"file":"registry.py","symbol":"build"}',
    ],
)
def test_reference_shaped_source_data_keeps_mutation_guard(tmp_path, expression):
    sources = {
        "registry.py": "DATA=" + expression + "\n",
        "app.py": """from registry import DATA
def forward(options):
    unknown_effect(options=options)
def route():
    alias=DATA
    forward(*[alias])
""",
    }
    summaries = ConfigSummaries(tmp_path, sources, {})
    assert summaries.resolve("app.py", "DATA") is None
    assert not summaries.immutable("app.py", "DATA")


def test_source_container_cannot_forge_a_callable_reference(tmp_path):
    sources = {
        "registry.py": """def build():
    return {"fast":"vendor/small"}
DATA=("ref", "registry.py", "build")
""",
        "app.py": "from registry import DATA\nMODELS=DATA()\n",
    }
    assert ConfigSummaries(tmp_path, sources, {}).resolve("app.py", "MODELS") is None


def test_effect_check_is_reused_for_a_source_global(tmp_path, monkeypatch):
    source = """def defaults():
    return {"model":"vendor/fixed"}
VALUE=defaults()
FIRST=VALUE.copy()
SECOND=VALUE.copy()
"""
    calls = []
    original = ConfigSummaries.modified_globals

    def count(tree, known_values=None, opaque_values=(), **kwargs):
        if (
            known_values
            and set(known_values) == {"VALUE"}
            and isinstance(known_values["VALUE"], dict)
        ):
            calls.append("VALUE")
        return original(tree, known_values, opaque_values, **kwargs)

    monkeypatch.setattr(ConfigSummaries, "modified_globals", staticmethod(count))
    summaries = ConfigSummaries(tmp_path, {"app.py": source}, {})
    assert summaries.resolve("app.py", "FIRST") is not None
    assert summaries.resolve("app.py", "SECOND") is not None
    assert calls == ["VALUE"]


@pytest.mark.asyncio
async def test_initializer_candidates_keep_runtime_unknown_and_block_replay(tmp_path):
    from airoute.models import RunOptions
    from airoute.planner import build_recipe
    from airoute.runner import run_recipe

    source = """def defaults():
    return {"fast":"vendor/small","deep":"vendor/large"}
MODELS=defaults()
def route():
    external_effect(MODELS)
    selected=request.get_json().get("model", "fast")
    return client.chat.completions.create(model=MODELS.get(selected,"vendor/small"),messages=[],max_tokens=32)
"""
    (tmp_path / "app.py").write_text(source)
    summaries = ConfigSummaries(tmp_path, {"app.py": source}, {})
    assert summaries.resolve("app.py", "MODELS") is None
    scan = scan_project(tmp_path, use_cache=False)
    route = next(route for route in scan.routes if route.name == "route")
    call = route.calls[0]
    assert call.model is None and call.unresolved
    model = next(field for field in call.inputs if field.field == "model")
    assert model.input_keys == ["model"] and model.completeness == "partial"
    assert {option.value for option in model.options} == {"vendor/small", "vendor/large"}
    assert all(
        any("initializer" in note.lower() for note in option.conditions) for option in model.options
    )
    recipe = build_recipe(route, scan)
    assert recipe.unresolved
    assert (
        await run_recipe(recipe, RunOptions(dry_run=False), api_key="fixture-not-a-key")
    ).status == "blocked"


def test_boundary_discovery_does_not_load_unrelated_helper_configuration(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text(
        'def route():\n    return client.chat.completions.create(model="vendor/fixed",messages=[],max_tokens=32)\n'
    )
    (tmp_path / "unrelated.py").write_text(
        "from unavailable import settings\ndef helper(value):\n    return value.process(settings)\n"
    )
    files = []
    original = ConfigSummaries.immutable

    def observe(self, file, name):
        files.append(file)
        return original(self, file, name)

    monkeypatch.setattr(ConfigSummaries, "immutable", observe)
    scan = scan_project(tmp_path, use_cache=False)
    assert next(route for route in scan.routes if route.name == "route").calls
    assert "unrelated.py" not in files


def test_dynamic_http_endpoint_still_resolves_imported_configuration(tmp_path):
    (tmp_path / "config.py").write_text('ENDPOINT="https://api.openai.com/v1/chat/completions"\n')
    (tmp_path / "app.py").write_text(
        'from config import ENDPOINT\ndef route():\n    return requests.post(ENDPOINT,json={"model":"vendor/fixed","messages":[],"max_tokens":32})\n'
    )
    scan = scan_project(tmp_path, use_cache=False)
    call = next(route for route in scan.routes if route.name == "route").calls[0]
    assert call.kind == "chat" and call.model == "vendor/fixed"


def test_unused_computed_global_is_not_evaluated_for_a_provider_call(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text(
        'def defaults():\n    return {"model":"vendor/unused"}\nUNUSED=defaults()\ndef route():\n    return client.chat.completions.create(model="vendor/fixed",messages=[],max_tokens=32)\n'
    )
    evaluated = []
    original = ConfigSummaries.resolve

    def observe(self, file, name):
        evaluated.append((file, name))
        return original(self, file, name)

    monkeypatch.setattr(ConfigSummaries, "resolve", observe)
    scan = scan_project(tmp_path, use_cache=False)
    assert (
        next(route for route in scan.routes if route.name == "route").calls[0].model
        == "vendor/fixed"
    )
    assert ("app.py", "UNUSED") not in evaluated


def test_forwarded_initializer_mapping_survives_model_normalization(tmp_path):
    (tmp_path / "app.py").write_text("""def defaults():
    return {"fast":"vendor/small","deep":"vendor/large"}
MODELS=defaults()
def resolve(model, models):
    model_id=str(model).strip().lower()
    model_name=None
    if model_id=="automatic":
        model_name="vendor/automatic"
    if not model_name:
        model_name=models.get(model_id)
    return model_name
def route():
    external_effect(MODELS)
    model=resolve(request.get_json().get("model"),MODELS)
    return client.chat.completions.create(model=model,messages=[],max_tokens=32)
""")
    scan = scan_project(tmp_path, use_cache=False)
    call = next(route for route in scan.routes if route.name == "route").calls[0]
    model = next(field for field in call.inputs if field.field == "model")
    assert call.model is None and model.completeness == "partial"
    assert model.input_keys == ["model"]
    assert {option.value for option in model.options if isinstance(option.value, str)} == {
        "vendor/small",
        "vendor/large",
        "vendor/automatic",
    }


def test_partial_mapping_candidates_survive_a_large_unknown_key():
    from airoute._source import substitute
    from airoute._values import TAG, describe, materialize, operation, sourced
    from airoute.models import SourceRef

    key = operation("input", key="model", source={"file": "app.py", "line": 1})
    for _ in range(8):
        key = {
            TAG: "choice",
            "alternatives": [
                {"condition": "first path", "value": key},
                {"condition": "second path", "value": key},
            ],
        }
    candidates = operation(
        "choice",
        alternatives=[
            {
                "condition": "Source initializer before unresolved effects",
                "value": sourced(
                    {"fast": "vendor/small", "deep": "vendor/large"},
                    {"file": "config.py", "line": 1},
                ),
            },
            {"condition": "Runtime value remains unknown", "value": operation("unknown")},
        ],
    )
    value = substitute(
        operation("get", container="{{input.models}}", key="{{input.key}}"),
        {"models": candidates, "key": key},
    )
    field = describe("model", value, SourceRef(file="app.py", line=2))
    assert field.completeness == "partial"
    assert field.input_keys == ["model"]
    assert {option.value for option in field.options} == {"vendor/small", "vendor/large"}
    assert materialize(value).startswith("{{input.runtime_")
