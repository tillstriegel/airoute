"""Healthy counterexamples for independent review repair cycle 1.

All audited snippets are synthetic data. Network transports deny contact.
"""

import httpx
import pytest
from rich.console import Console
from textual.widgets import Select

from airoute._config import ConfigSummaries
from airoute.models import (
    CallSite,
    InputOption,
    Recipe,
    RecipeStep,
    RequestInput,
    Route,
    RunOptions,
    RunRecord,
    ScanResult,
    SourceRef,
)
from airoute.planner import build_recipe
from airoute.presentation import digest, grouped_findings
from airoute.reports import _scoped, render_html, render_markdown
from airoute.rules import audit_route
from airoute.runner import run_recipe
from airoute.scanner import scan_project
from airoute.storage import ProjectStore
from airoute.tui import AirouteApp, build_overview


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("No network is authorized")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny)


def scan_source(root, source, *, name="app.py", state=None, cache=False):
    root.mkdir(exist_ok=True)
    (root / name).write_text(source)
    return scan_project(root, use_cache=cache, state_dir=state)


def only_call(scan, name="route"):
    return next(route for route in scan.routes if route.name == name).calls[0]


def field(call, name):
    return next(item for item in call.inputs if item.field == name)


@pytest.mark.parametrize("expression", ["list(TEXT)", "tuple(TEXT)", "set(TEXT)", "str(12345678)"])
def test_A1_container_allocation_is_refused_at_small_limit(tmp_path, monkeypatch, expression):
    monkeypatch.setattr(ConfigSummaries, "CONTAINER_LIMIT", 4, raising=False)
    if expression.startswith("str"):
        monkeypatch.setattr(ConfigSummaries, "TEXT_LIMIT", 4, raising=False)
    source = 'TEXT = "abcdefgh"\nVALUE = ' + expression + "\n"
    summaries = ConfigSummaries(tmp_path, {"config.py": source}, {})
    assert summaries.resolve("config.py", "VALUE") is None


def test_A1_repeated_construction_consumes_aggregate_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(ConfigSummaries, "ALLOCATION_LIMIT", 80, raising=False)
    source = """
def construct():
    result = []
    for item in [1,2,3,4,5,6,7,8]:
        current = list("abcdefgh")
        result.append(current)
    return result
VALUE = construct()
"""
    assert (
        ConfigSummaries(tmp_path, {"config.py": source}, {}).resolve("config.py", "VALUE") is None
    )


@pytest.mark.parametrize(
    "name, source",
    [
        (
            "app.py",
            """def route():
    return requests.post("https://api.openai.com/v1/chat/completions", json=request.get_json())
""",
        ),
        (
            "app.js",
            """function route(body) {
    return fetch("https://api.openai.com/v1/chat/completions", {method:"POST", body:body});
}""",
        ),
    ],
)
def test_A2_dynamic_http_body_stays_unknown_without_crash(tmp_path, name, source):
    scan = scan_source(tmp_path, source, name=name)
    call = only_call(scan)
    assert "__dynamic_payload__" in call.request
    assert call.unresolved
    assert build_recipe(scan.routes[0], scan).unresolved
    scan.model_dump_json()


@pytest.mark.parametrize(
    "expression",
    [
        '''f"Question: {request.get_json().get('question')}"''',
        """"Question: {}".format(request.get_json().get('question'))""",
        '''f"Question: {request.get_json().get('question')!r:>20}"''',
    ],
)
@pytest.mark.asyncio
async def test_A3_interpolation_retains_input_and_blocks_live_replay(tmp_path, expression):
    source = (
        'def route():\n    return client.chat.completions.create(model="vendor/fixed", messages=[{"role":"user","content":'
        + expression
        + "}], max_tokens=16)\n"
    )
    scan = scan_source(tmp_path, source)
    call = only_call(scan)
    assert field(call, "messages").input_keys == ["question"]
    assert field(call, "messages").completeness != "finite"
    assert "__airoute_value__" not in call.request["messages"][0]["content"]
    recipe = build_recipe(scan.routes[0], scan)
    assert recipe.unresolved
    assert Recipe.model_validate_json(recipe.model_dump_json()) == recipe
    dry = await run_recipe(recipe, RunOptions())
    assert dry.status == "dry_run"
    live = await run_recipe(recipe, RunOptions(dry_run=False), api_key="fixture-not-a-key")
    assert live.status == "blocked"
    assert any("explicit gaps" in warning for warning in live.warnings)


def test_A3_static_formatting_preserves_python_values(tmp_path):
    scan = scan_source(
        tmp_path,
        """def route():
    return client.chat.completions.create(model="vendor/fixed",messages=[{"role":"user","content":f"Value {3.14159:.2f} {'ok'!r}"}],max_tokens=16)
""",
    )
    assert only_call(scan).request["messages"][0]["content"] == "Value 3.14 'ok'"


@pytest.mark.parametrize(
    "mutation",
    [
        'OPTIONS["model"] = "vendor/new"',
        'OPTIONS.update({"model":"vendor/new"})',
        'ALIAS = OPTIONS\nALIAS["model"] = "vendor/new"',
        'if runtime_flag:\n    OPTIONS["model"] = "vendor/new"',
        'for entry in [1]:\n    OPTIONS["model"] = "vendor/new"',
        'def change():\n    OPTIONS["model"] = "vendor/new"\nchange()',
    ],
)
def test_A4_mutated_computed_global_is_updated_or_unknown(tmp_path, mutation):
    scan = scan_source(
        tmp_path,
        """def defaults():
    return {"model":"vendor/old", "messages":[], "max_tokens":16}
OPTIONS=defaults()
"""
        + mutation
        + """
def route():
    return client.chat.completions.create(**OPTIONS)
""",
    )
    call = only_call(scan)
    assert call.model != "vendor/old"
    assert call.model == "vendor/new" or call.unresolved
    assert call.model == "vendor/new" or build_recipe(scan.routes[0], scan).unresolved


def test_A5_callback_binding_is_local_to_each_invocation(tmp_path):
    scan = scan_source(
        tmp_path,
        """def invoke(fn):
    return fn()
def ask():
    return client.chat.completions.create(model="vendor/fixed",messages=[],max_tokens=16)
def real():
    return invoke(ask)
@app.post("/innocent")
def innocent():
    return invoke(print)
""",
    )
    assert only_call(scan, "real").model == "vendor/fixed"
    assert not any("innocent" in r.name and r.calls for r in scan.routes)


@pytest.mark.parametrize(
    "guard",
    [
        'if model not in ALLOWED:\n        raise ValueError("invalid")\n    else:\n        model="vendor/fixed"',
        'if model in ALLOWED:\n        model="vendor/fixed"\n    else:\n        return "invalid"',
    ],
)
def test_A6_surviving_guard_branch_retains_override(tmp_path, guard):
    scan = scan_source(
        tmp_path,
        """ALLOWED=("vendor/a","vendor/b")
def route():
    model=request.get_json().get("model")
    """
        + guard
        + """
    return client.chat.completions.create(model=model,messages=[],max_tokens=16)
""",
    )
    call = only_call(scan)
    assert call.model == "vendor/fixed"
    assert field(call, "model").input_keys == []


@pytest.mark.parametrize(
    "lookup, expected",
    [
        ("MODELS[model]", {"vendor/a"}),
        ('MODELS.get(model, "vendor/fallback")', {"vendor/a"}),
    ],
)
def test_A7_mapping_projects_proven_accepted_keys(tmp_path, lookup, expected):
    scan = scan_source(
        tmp_path,
        """MODELS={"fast":"vendor/a","image":"vendor/image"}
def route():
    model=request.get_json().get("model")
    alias=model
    if alias not in ("fast",):
        raise ValueError("invalid")
    return client.chat.completions.create(model="""
        + lookup
        + """,messages=[],max_tokens=16)
""",
    )
    model = field(only_call(scan), "model")
    assert {option.value for option in model.options} == expected
    assert model.input_keys == ["model"]
    assert model.completeness == "finite"


@pytest.mark.parametrize("value", ['"\\ud83d"', '{"\\ud83d": "one", "\\\\ud83d": "two"}'])
def test_A8_computed_unicode_survives_every_serialized_consumer(tmp_path, value):
    source = (
        """def text():
    return """
        + value
        + """
PROMPT=text()
def route():
    return client.chat.completions.create(model="vendor/fixed",messages=[{"role":"user","content":PROMPT}],max_tokens=16)
"""
    )
    project = tmp_path / "project"
    state = tmp_path / "state"
    cold = scan_source(project, source, state=state, cache=True)
    warm = scan_project(project, state_dir=state, use_cache=True)
    assert warm.files_cached == 1
    for scan in [cold, warm]:
        assert scan.warnings
        call = only_call(scan)
        assert call.unresolved
        serialized = scan.model_dump_json()
        assert ScanResult.model_validate_json(serialized) == scan
        recipe = build_recipe(scan.routes[0], scan)
        assert recipe.unresolved
        recipe.model_dump_json()
        render_html(scan).encode("utf-8")
        render_markdown(scan).encode("utf-8")
        store = ProjectStore(project, state)
        store.save_scan(scan)
        assert store.load_scan() == scan


@pytest.mark.parametrize(
    "content", ['"influence"', '{"influence":"influence", "kind":"influence"}']
)
def test_A9_literal_influence_is_not_an_internal_operation(tmp_path, content):
    scan = scan_source(
        tmp_path,
        'def route():\n    return client.chat.completions.create(model="vendor/fixed",messages=[{"role":"user","content":'
        + content
        + "}],max_tokens=16)\n",
    )
    call = only_call(scan)
    assert call.resolution == "reconstructed"
    assert not any("influence-only" in gap for gap in build_recipe(scan.routes[0], scan).unresolved)


def test_S1_foreign_records_are_rejected_on_name_and_list_paths(tmp_path):
    project = tmp_path / "local"
    project.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    store = ProjectStore(project, tmp_path / "state")
    local = Recipe(
        name="Local display name", route_id="local", project_root=str(project), steps=[], cases=[]
    )
    store.save_recipe(local)
    remote = local.model_copy(
        update={"name": "Foreign display name", "route_id": "foreign", "project_root": str(foreign)}
    )
    (store._directory("recipes") / "foreign.json").write_text(remote.model_dump_json())
    foreign_run = RunRecord(
        id="foreign-run",
        recipe_name="Foreign",
        route_id="foreign",
        options=RunOptions(),
        recipe_snapshot=remote,
    )
    local_run = foreign_run.model_copy(update={"id": "local-run", "recipe_snapshot": local})
    store.save_run(local_run)
    (store._directory("runs") / "foreign.json").write_text(foreign_run.model_dump_json())
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        store.load_recipe("Foreign display name")
    assert store.load_recipe("Local display name") == local
    with pytest.warns(UserWarning):
        assert [r.route_id for r in store.list_recipes()] == ["local"]
    with pytest.warns(UserWarning):
        assert [r.id for r in store.list_runs()] == ["local-run"]


def test_S2_bound_counts_use_actual_exhaustion_not_bounded_word():
    ref = SourceRef(file="app.py", line=1)
    conditional = Route(
        id="conditional",
        name="conditional",
        entrypoint=ref,
        unresolved=[
            "Conditional/loop paths are mapped as possible calls; encode branch conditions and bounded repetitions in the recipe before execution."
        ],
    )
    bounded = conditional.model_copy(
        update={
            "id": "bounded",
            "unresolved": [
                "Graph expansion bound reached (512 wrappers / 256 calls per route); remaining paths are unknown."
            ],
        }
    )
    scan = ScanResult(project_root="/project", routes=[conditional], coverage={"bounded_routes": 0})
    assert _scoped(scan, "production").coverage["bounded_routes"] == 0
    assert digest(scan)["bounded_routes"] == 0
    scan.routes.append(bounded)
    assert _scoped(scan, "production").coverage["bounded_routes"] == 1
    assert digest(scan)["bounded_routes"] == 1


def test_S3_grouped_findings_include_only_producing_contexts():
    source = SourceRef(file="provider.py", line=4)
    safe = CallSite(
        id="safe",
        source=source,
        callee="client.chat.completions.create",
        model="vendor/a",
        parameters={"max_tokens": 16},
        request={"max_tokens": 16},
    )
    unsafe = safe.model_copy(
        update={
            "id": "uncapped",
            "model": "vendor/b",
            "parameters": {},
            "request": {},
            "conditions": ["fallback"],
            "loop_depth": 2,
        }
    )
    normal = unsafe.model_copy(update={"id": "normal", "conditions": [], "loop_depth": 0})
    route = Route(id="route", name="route", entrypoint=source, calls=[safe, unsafe, normal])
    route.findings = audit_route(route)
    finding = next(f for f in grouped_findings(route) if f.rule_id == "output.unbounded")
    contexts = finding.details["affected_routes"][0]["call_contexts"]
    assert [context["call_id"] for context in contexts] == ["uncapped", "normal"]
    assert contexts[0]["conditions"] == ["fallback"] and contexts[0]["loop_depth"] == 2


def config_route():
    source = SourceRef(file="service.py", line=2)
    fixed = CallSite(
        id="fixed",
        source=source,
        callee="client.chat.completions.create",
        model="vendor/a",
        parameters={"max_tokens": 16},
        inputs=[
            RequestInput(
                field="model",
                origin="literal",
                completeness="finite",
                options=[InputOption(value="vendor/a")],
            )
        ],
    )
    selected = fixed.model_copy(
        update={
            "id": "selected",
            "model": "vendor/b",
            "parameters": {"max_tokens": 128},
            "inputs": [
                RequestInput(
                    field="model",
                    origin="request",
                    input_keys=["model"],
                    completeness="finite",
                    options=[InputOption(value="vendor/b")],
                )
            ],
        }
    )
    return Route(id="mixed", name="Mixed configs", entrypoint=source, calls=[fixed, selected])


def test_S4_overview_discloses_differing_and_identical_configs():
    route = config_route()
    console = Console(record=True, width=120)
    console.print(build_overview(route))
    text = console.export_text()
    assert "vendor/a" in text and "model" in text
    assert "path-specific" in text and "2" in text
    identical = route.model_copy(
        update={"calls": [route.calls[0], route.calls[0].model_copy(update={"id": "repeat"})]}
    )
    console = Console(record=True, width=120)
    console.print(build_overview(identical))
    assert "1 configuration" in console.export_text()


@pytest.mark.parametrize("size", [(120, 38), (80, 24)])
@pytest.mark.asyncio
async def test_S5_export_uses_selected_scope_including_test_only(tmp_path, size):
    (tmp_path / "service.py").write_text("def helper():\n    pass\n")
    route = config_route()
    route.name = "TestOnlyRoute"
    route.scope = "test"
    scan = ScanResult(project_root=str(tmp_path), routes=[route])
    app = AirouteApp(tmp_path, initial_scan=scan, state_dir=tmp_path / "records")
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        assert app.query_one("#route-scope", Select).value == "all"
        for scope in ["all", "test", "production"]:
            app.query_one("#route-scope", Select).value = scope
            await pilot.pause()
            app.action_export()
            report = (app.store.path / "reports/audit.html").read_text()
            assert f"Scope: <b>{scope}</b>" in report
            assert ("TestOnlyRoute" in report) == (scope != "production")


def test_A1_transient_allocations_refuse_before_serialization(tmp_path, monkeypatch):
    monkeypatch.setattr(ConfigSummaries, "ALLOCATION_LIMIT", 3000)
    source = """
def construct():
    for item in [1,2,3,4,5,6,7,8]:
        current = list("abcdefgh")
    return "ok"
VALUE = construct()
"""
    import airoute._config as config

    serialized = []
    original = config.json.dumps

    def record(*args, **kwargs):
        serialized.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(config.json, "dumps", record)
    assert (
        ConfigSummaries(tmp_path, {"config.py": source}, {}).resolve("config.py", "VALUE") is None
    )
    assert serialized == []
    short = source.replace("[1,2,3,4,5,6,7,8]", "[1]")
    assert (
        ConfigSummaries(tmp_path, {"config.py": short}, {}).resolve("config.py", "VALUE")["value"]
        == "ok"
    )


def test_A1_summaries_share_a_lifetime_allocation_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(ConfigSummaries, "TOTAL_ALLOCATION_LIMIT", 4000)
    summaries = ConfigSummaries(
        tmp_path, {"config.py": 'TEXT="abcdefgh"\nFIRST=list(TEXT)\nSECOND=list(TEXT)\n'}, {}
    )
    assert summaries.resolve("config.py", "FIRST") is not None
    assert summaries.resolve("config.py", "SECOND") is None


@pytest.mark.parametrize(
    "body",
    [
        'OPTIONS["model"]="vendor/new"',
        'ALIAS=OPTIONS\n    ALIAS.update({"model":"vendor/new"})',
        "change()\n",
    ],
)
def test_A4_runtime_global_mutations_do_not_replay_initializer(tmp_path, body):
    scan = scan_source(
        tmp_path,
        """def defaults():
    return {"model":"vendor/old","messages":[],"max_tokens":16}
OPTIONS=defaults()
def change():
    global OPTIONS
    OPTIONS={"model":"vendor/new","messages":[],"max_tokens":16}
def route():
    """
        + body
        + """
    return client.chat.completions.create(**OPTIONS)
""",
    )
    call = only_call(scan)
    assert call.model != "vendor/old"
    assert call.model == "vendor/new" or call.unresolved


def test_A4_imported_mutated_configuration_is_not_reinjected(tmp_path):
    (tmp_path / "config.py").write_text(
        'def defaults():\n    return {"model":"vendor/old","messages":[],"max_tokens":16}\nOPTIONS=defaults()\n'
    )
    scan = scan_source(
        tmp_path,
        """from config import OPTIONS
OPTIONS.update({"model":"vendor/new"})
def route():
    return client.chat.completions.create(**OPTIONS)
""",
    )
    call = only_call(scan)
    assert call.model != "vendor/old"
    assert call.model == "vendor/new" or call.unresolved


@pytest.mark.asyncio
async def test_A3_interpolation_through_helper_retains_request_dependency(tmp_path):
    scan = scan_source(
        tmp_path,
        """def prompt(question):
    return f"Question: {question}"
def route():
    return client.chat.completions.create(model="vendor/fixed", messages=[{"role":"user","content":prompt(request.get_json().get("question"))}],max_tokens=16)
""",
    )
    call = only_call(scan)
    assert field(call, "messages").input_keys == ["question"]
    assert "__airoute_value__" not in call.request["messages"][0]["content"]
    assert call.request["messages"][0]["content"].startswith("Question: ")
    assert build_recipe(scan.routes[0], scan).unresolved


def test_A7_nested_guards_intersect_and_unmapped_fallback_is_explicit(tmp_path):
    scan = scan_source(
        tmp_path,
        """MODELS={"fast":"vendor/a","image":"vendor/image"}
def route():
    model=request.get_json().get("model")
    if model not in ("fast","image","missing"):
        raise ValueError("invalid")
    if model not in ("fast","missing"):
        raise ValueError("invalid")
    return client.chat.completions.create(model=MODELS.get(model),messages=[],max_tokens=16)
""",
    )
    model = field(only_call(scan), "model")
    assert {(o.input_value, o.value) for o in model.options} == {
        ("fast", "vendor/a"),
        ("missing", None),
    }
    assert model.completeness == "finite"


@pytest.mark.asyncio
async def test_S1_rejected_foreign_name_cannot_reach_live_runner(tmp_path):
    from airoute.models import TestCase as Case

    project = tmp_path / "project"
    project.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    store = ProjectStore(project, tmp_path / "records")
    local = Recipe(
        name="Local",
        route_id="local",
        project_root=str(project),
        steps=[
            RecipeStep(
                id="one",
                model="vendor/fixed",
                request={"messages": [{"role": "user", "content": "fixture"}]},
            )
        ],
        cases=[Case(id="case", name="case")],
    )
    store.save_recipe(local)
    bad = local.model_copy(
        update={"name": "Foreign", "route_id": "foreign", "project_root": str(foreign)}
    )
    (store._directory("recipes") / "bad.json").write_text(bad.model_dump_json())

    async def live_saved(name):
        recipe = store.load_recipe(name)
        return await run_recipe(recipe, RunOptions(dry_run=False), api_key="fixture-not-a-key")

    with pytest.warns(UserWarning), pytest.raises(ValueError):
        await live_saved("Foreign")
    dry = await run_recipe(store.load_recipe("local"), RunOptions())
    assert dry.status == "dry_run"
    legacy = local.model_copy(update={"project_root": "", "name": "Legacy", "route_id": "legacy"})
    store.save_recipe(legacy)
    assert store.load_recipe("legacy") == legacy


def test_A7_subscription_does_not_invent_none_for_unmapped_key(tmp_path):
    scan = scan_source(
        tmp_path,
        """MODELS={"fast":"vendor/a","image":"vendor/image"}
def route():
    model=request.get_json().get("model")
    if model not in ("fast","missing"):
        raise ValueError("invalid")
    return client.chat.completions.create(model=MODELS[model],messages=[],max_tokens=16)
""",
    )
    model = field(only_call(scan), "model")
    assert [(o.input_value, o.value) for o in model.options] == [("fast", "vendor/a")]


def test_A7_mapping_branches_keep_only_accepted_key_and_conditions(tmp_path):
    scan = scan_source(
        tmp_path,
        """MODELS={"fast":"vendor/a","image":"vendor/image"}
if runtime_flag:
    MODELS={"fast":"vendor/b","image":"vendor/other-image"}
def route():
    model=request.get_json().get("model")
    if model not in ("fast",):
        raise ValueError("invalid")
    return client.chat.completions.create(model=MODELS[model],messages=[],max_tokens=16)
""",
    )
    model = field(only_call(scan), "model")
    assert {o.value for o in model.options} == {"vendor/a", "vendor/b"}
    assert all(o.input_value == "fast" and o.conditions for o in model.options)


def test_A8_computed_valid_pair_remains_valid_without_unicode_gap(tmp_path):
    scan = scan_source(
        tmp_path,
        r"""def text():
    return "\ud83d\ude00"
PROMPT=text()
def route():
    return client.chat.completions.create(model="vendor/fixed",messages=[{"role":"user","content":PROMPT}],max_tokens=16)
""",
    )
    assert only_call(scan).request["messages"][0]["content"] == "😀"
    assert not scan.warnings
    scan.model_dump_json()


def test_A1_global_invalidation_visits_repeated_helpers_once(monkeypatch):
    import ast

    source = "def leaf():\n    return {}\n"
    previous = "leaf"
    for index in range(8):
        name = f"helper{index}"
        source += f"def {name}():\n    {previous}()\n    return {previous}()\n"
        previous = name
    source += f"OPTIONS={previous}()\n"
    tree = ast.parse(source)
    original = ast.walk
    visits = []

    def record(node):
        visits.append(node)
        return original(node)

    monkeypatch.setattr(ast, "walk", record)
    ConfigSummaries.modified_globals(tree)
    assert len(visits) < 100
