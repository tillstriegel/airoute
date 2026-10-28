"""Cycle 2 invariant regressions. Audited source is synthetic and never imported."""

import httpx
import pytest

from airoute._config import ConfigSummaries
from airoute.models import RunOptions, ScanResult
from airoute.planner import build_recipe
from airoute.runner import run_recipe
from airoute.scanner import scan_project
from airoute.storage import ProjectStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("No network is authorized")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny)


def route(scan, name="route"):
    return next(item for item in scan.routes if item.name == name)


@pytest.mark.parametrize(
    "helpers, invocation",
    [
        ('def change(options):\n    options["model"]="vendor/new"', "change(OPTIONS)"),
        (
            'def change(options):\n    alias=options\n    alias.update(model="vendor/new")',
            "change(options=OPTIONS)",
        ),
        (
            'def change(options):\n    options["model"]="vendor/new"',
            "alias=OPTIONS\n    change(alias)",
        ),
        ('def change(options):\n    options["model"]="vendor/new"', "change(*[OPTIONS])"),
        (
            'def change(options):\n    options["model"]="vendor/new"',
            'change(**{"options":OPTIONS})',
        ),
        (
            'def inner(options):\n    options["model"]="vendor/new"\ndef change(options):\n    inner(options)',
            "change(OPTIONS)",
        ),
        ("def change(options):\n    external(options=options)", "change(OPTIONS)"),
        (
            'def change(options):\n    options["model"]="vendor/new"',
            "forward=change\n    forward(OPTIONS)",
        ),
        (
            'def identity(options):\n    return options\ndef change(options):\n    options["model"]="vendor/new"',
            "alias=identity(OPTIONS)\n    change(alias)",
        ),
    ],
)
def test_A4_argument_effects_cannot_reinject_stale_initializer(tmp_path, helpers, invocation):
    source = (
        """def defaults():
    return {"model":"vendor/old","messages":[],"max_tokens":16}
OPTIONS=defaults()
"""
        + helpers
        + "\ndef route():\n    "
        + invocation
        + """
    return client.chat.completions.create(model=OPTIONS["model"],messages=[],max_tokens=16)
"""
    )
    (tmp_path / "app.py").write_text(source)
    assert ConfigSummaries(tmp_path, {"app.py": source}, {}).resolve("app.py", "OPTIONS") is None
    scan = scan_project(tmp_path, use_cache=False)
    call = route(scan).calls[0]
    assert call.model != "vendor/old"
    assert call.unresolved
    assert build_recipe(route(scan), scan).unresolved


@pytest.mark.parametrize(
    "invocation",
    [
        "external(OPTIONS)",
        "external(options=OPTIONS)",
        "external(*[OPTIONS])",
        'external(**{"options":OPTIONS})',
    ],
)
def test_A4_imported_mutable_argument_effects_are_unknown(tmp_path, invocation):
    (tmp_path / "config.py").write_text(
        'OPTIONS={"model":"vendor/old","messages":[],"max_tokens":16}\n'
    )
    (tmp_path / "app.py").write_text(
        "from config import OPTIONS\ndef route():\n    "
        + invocation
        + '\n    return client.chat.completions.create(model=OPTIONS["model"],messages=[],max_tokens=16)\n'
    )
    scan = scan_project(tmp_path, use_cache=False)
    assert route(scan).calls[0].model != "vendor/old"
    assert build_recipe(route(scan), scan).unresolved


@pytest.mark.parametrize(
    "reader",
    [
        'return options["model"]',
        'return options.get("model")',
        'alias=options\n    return alias.get("model")',
        'return dict(options).get("model")',
        "return inner(options)",
    ],
)
def test_A4_proven_data_readers_preserve_summaries(tmp_path, reader):
    source = (
        """def defaults():
    return {"model":"vendor/fixed","messages":[],"max_tokens":16}
OPTIONS=defaults()
def inner(options):
    return options["model"]
def read(options):
    """
        + reader
        + """
def route():
    read(OPTIONS)
    return client.chat.completions.create(model=OPTIONS.get("model"),messages=[],max_tokens=16)
"""
    )
    (tmp_path / "app.py").write_text(source)
    summaries = ConfigSummaries(tmp_path, {"app.py": source}, {})
    assert summaries.resolve("app.py", "OPTIONS") is not None
    scan = scan_project(tmp_path, use_cache=False)
    assert route(scan).calls[0].model == "vendor/fixed"
    assert not build_recipe(route(scan), scan).unresolved


@pytest.mark.parametrize(
    "expression",
    [
        'f"Prompt: {PROMPT}"',
        '"Prompt: {}".format(PROMPT)',
        "render(PROMPT)",
        '"Prompt: " + PROMPT',
        'f"Prompt: {PROMPT!r}"',
    ],
)
@pytest.mark.parametrize(
    "literal, expected, review",
    [
        ('"\\ud83d"', r"\ud83d", True),
        ('"\\ud83d\\ude00"', "😀", False),
        ('"\\\\ud83d"', r"\ud83d", False),
    ],
)
@pytest.mark.asyncio
async def test_A8_string_folds_keep_call_specific_review_through_replay(
    tmp_path, expression, literal, expected, review
):
    project, state = tmp_path / "project", tmp_path / "state"
    project.mkdir()
    (project / "app.py").write_text(
        "def text():\n    return "
        + literal
        + """
PROMPT=text()
def render(value):
    return "Prompt: {}".format(value)
def route():
    return client.chat.completions.create(model="vendor/fixed",messages=[{"role":"user","content":"""
        + expression
        + """}],max_tokens=16)
def fixed():
    return client.chat.completions.create(model="vendor/fixed",messages=[{"role":"user","content":"ok"}],max_tokens=16)
"""
    )
    cold = scan_project(project, state_dir=state)
    warm = scan_project(project, state_dir=state)
    assert warm.files_cached == 1
    store = ProjectStore(project, state)
    for scan in [cold, warm]:
        assert ScanResult.model_validate_json(scan.model_dump_json()) == scan
        store.save_scan(scan)
        restored = store.load_scan()
        call = route(restored).calls[0]
        content = call.request["messages"][0]["content"]
        assert expected in content
        assert "__airoute_value__" not in content
        assert bool(call.unresolved) == review
        recipe = build_recipe(route(restored), restored)
        assert bool(recipe.unresolved) == review
        store.save_recipe(recipe)
        saved = store.load_recipe(recipe.route_id)
        assert saved == recipe
        assert (await run_recipe(saved, RunOptions())).status == "dry_run"
        if review:
            assert (
                await run_recipe(saved, RunOptions(dry_run=False), api_key="fixture-not-a-key")
            ).status == "blocked"
        fixed = route(restored, "fixed")
        assert not fixed.calls[0].unresolved
        assert not build_recipe(fixed, restored).unresolved


@pytest.mark.parametrize(
    "setup, invocation",
    [
        ('def read(options):\n    return options["model"]', "read=external\n    read(OPTIONS)"),
        ('def read(options):\n    return options["model"]', "len=external\n    len(OPTIONS)"),
        ('@external\ndef read(options):\n    return options["model"]', "read(OPTIONS)"),
        ("ALIAS=OPTIONS", "external(options=ALIAS)"),
        ('def change(options=OPTIONS):\n    options["model"]="vendor/new"', "change()"),
        ("", "alias=OPTIONS\n    def inner():\n        external(alias)\n    inner()"),
    ],
)
def test_A4_effect_identity_defaults_and_captured_aliases(tmp_path, setup, invocation):
    source = (
        """def defaults():
    return {"model":"vendor/old","messages":[],"max_tokens":16}
OPTIONS=defaults()
"""
        + setup
        + "\ndef route():\n    "
        + invocation
        + '\n    return client.chat.completions.create(model=OPTIONS["model"],messages=[],max_tokens=16)\n'
    )
    (tmp_path / "app.py").write_text(source)
    assert ConfigSummaries(tmp_path, {"app.py": source}, {}).resolve("app.py", "OPTIONS") is None
    scan = scan_project(tmp_path, use_cache=False)
    assert route(scan).calls[0].model != "vendor/old"
    assert build_recipe(route(scan), scan).unresolved


def test_A4_keyword_effect_at_module_scope_invalidates_summary(tmp_path):
    source = """def defaults():
    return {"model":"vendor/old","messages":[],"max_tokens":16}
OPTIONS=defaults()
def change(options):
    options["model"]="vendor/new"
change(options=OPTIONS)
"""
    assert ConfigSummaries(tmp_path, {"app.py": source}, {}).resolve("app.py", "OPTIONS") is None


@pytest.mark.parametrize(
    "invocation",
    [
        'if runtime_flag:\n        alias=OPTIONS\n    else:\n        alias="fixed"\n    external(alias)',
        'if runtime_flag:\n        alias="fixed"\n    else:\n        alias=OPTIONS\n    external(alias)',
        "if (alias := OPTIONS):\n        external(alias)",
        "for alias in [OPTIONS]:\n        external(alias)",
        "external(alias := OPTIONS)\n    external(alias)",
        'change=OPTIONS.__setitem__\n    change("model", "vendor/new")',
        'alias=OPTIONS.get("messages")\n    external(alias)',
    ],
)
def test_A4_mutable_alias_projections_and_control_flow(tmp_path, invocation):
    source = (
        """def defaults():
    return {"model":"vendor/old","messages":[],"max_tokens":16}
OPTIONS=defaults()
def route():
    """
        + invocation
        + '\n    return client.chat.completions.create(model=OPTIONS["model"],messages=[],max_tokens=16)\n'
    )
    assert ConfigSummaries(tmp_path, {"app.py": source}, {}).resolve("app.py", "OPTIONS") is None


def test_A8_shared_provenance_is_visited_once_when_checking_operations():
    from airoute._values import TAG, contains_operation

    visits = []

    class Record(dict):
        def values(self):
            visits.append(1)
            return super().values()

    value = Record({TAG: "source", "value": "literal", "source": {"file": "app.py", "line": 1}})
    for _ in range(12):
        value = Record(left=value, right=value)
    assert not contains_operation(value, "influence")
    assert len(visits) <= 13
    assert contains_operation([value, {TAG: "influence", "dependencies": []}], "influence")
