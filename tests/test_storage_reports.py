import pytest

from airoute.models import Finding, Recipe, Route, RunOptions, RunRecord, ScanResult, SourceRef
from airoute.models import CallSite, RequestInput, InputOption
from airoute.presentation import digest, grouped_findings
from airoute.reports import _comparison, render_html, render_markdown
from airoute.storage import ProjectStore


def test_project_records_round_trip_and_ids_cannot_escape(tmp_path):
    store = ProjectStore(tmp_path)
    recipe = Recipe(name="Review", route_id="../../outside", steps=[], cases=[])
    path = store.save_recipe(recipe)
    assert path.resolve().is_relative_to((tmp_path / ".airoute").resolve())
    assert store.load_recipe(recipe.route_id) == recipe
    assert store.load_recipe(path) == recipe
    assert not (tmp_path.parent / "outside.json").exists()


def test_symlinked_state_directory_cannot_redirect_writes(tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (tmp_path / ".airoute").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ProjectStore(tmp_path).save_scan(ScanResult(project_root=str(tmp_path)))
    assert not list(outside.iterdir())


def test_external_state_rejects_symlink_ancestors_and_mismatched_records(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    records = tmp_path / "records"
    records.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(records, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ProjectStore(project, alias / "nested")
    store = ProjectStore(project, records)
    store.save_scan(ScanResult(project_root=str(project)))
    (records / "scan.json").write_text(ScanResult(project_root=str(tmp_path)).model_dump_json())
    with pytest.raises(ValueError, match="different project"):
        store.load_scan()


def test_reports_escape_untrusted_source_and_do_not_invent_measurements():
    attack = '</summary><script>alert("x")</script>'
    source = SourceRef(file="routes.py", line=10)
    finding = Finding(
        id="one",
        rule_id="context",
        title=attack,
        description=attack,
        recommendation="Bound history",
        source=source,
    )
    scan = ScanResult(
        project_root=attack,
        routes=[Route(id="test", name=attack, entrypoint=source, findings=[finding])],
    )
    rendered = render_html(scan)
    assert attack not in rendered
    assert "&lt;script&gt;" in rendered
    assert "No experiments yet" in rendered
    md = render_markdown(scan)
    assert "no measured savings" in md


def test_reports_keep_exact_options_and_group_shared_findings():
    source = SourceRef(file="provider.py", line=12)
    field = RequestInput(
        field="model",
        origin="request",
        input_keys=["choice"],
        completeness="finite",
        options=[
            InputOption(input_value="fast", value="vendor/small"),
            InputOption(input_value="<script>", value="vendor/large"),
        ],
        sources=[source],
    )
    call = CallSite(
        id="call", source=source, callee="client.chat.completions.create", inputs=[field]
    )
    finding = Finding(
        id="finding",
        rule_id="output.unbounded",
        title="No visible cap",
        description="Check defaults",
        recommendation="Verify limits",
        source=source,
    )
    routes = [
        Route(
            id=name,
            name=name,
            entrypoint=source,
            calls=[call.model_copy(update={"conditions": [name]})],
            findings=[finding],
        )
        for name in ("first", "second")
    ]
    scan = ScanResult(project_root="/project", routes=routes)
    assert digest(scan)["boundaries"]["production"] == 1
    assert len(grouped_findings(scan)) == 1
    assert len(grouped_findings(scan)[0].details["affected_routes"]) == 2
    rendered = render_html(scan)
    assert "vendor/small" in rendered and "vendor/large" in rendered
    assert "&lt;script&gt;" in rendered and '<script>"' not in rendered
    assert "2 affected route contexts" in rendered
    assert "vendor/large" in render_markdown(scan)


def test_shared_loop_finding_keeps_individual_call_contexts():
    source = SourceRef(file="provider.py", line=10)
    calls = [
        CallSite(
            id=str(index),
            source=source,
            callee="client.chat.completions.create",
            conditions=[condition],
            loop_depth=index + 1,
        )
        for index, condition in enumerate(["enabled", "fallback"])
    ]
    findings = [
        Finding(
            id=call.id,
            rule_id="workflow.loop",
            title="Loop",
            description="Per-path loop",
            recommendation="Verify bounds",
            source=source,
            details={"conditions": call.conditions, "loop_depth": call.loop_depth},
        )
        for call in calls
    ]
    route = Route(id="route", name="route", entrypoint=source, calls=calls, findings=findings)
    grouped = grouped_findings(route)
    assert len(grouped) == 1
    assert grouped[0].details["finding_instances"] == 2
    contexts = grouped[0].details["affected_routes"]
    assert len(contexts) == 1
    assert {tuple(item["conditions"]) for item in contexts[0]["call_contexts"]} == {
        ("enabled",),
        ("fallback",),
    }


def test_interrupted_temp_record_is_ignored_and_corrupt_run_is_visible(tmp_path):
    store = ProjectStore(tmp_path)
    directory = store._directory("runs", create=True)
    (directory / ".partial.tmp").write_text("{")
    (directory / "broken.json").write_text("{")
    with pytest.warns(UserWarning, match="Skipped unreadable"):
        assert store.list_runs() == []


@pytest.mark.parametrize(
    "candidate_rate,status,expected",
    [
        (1.0, "completed", "50.0% lower"),
        (0.8, "completed", "smaller share"),
        (1.0, "budget_exhausted", "did not complete"),
        (None, "completed", "not available"),
    ],
)
def test_savings_report_requires_completed_quality_comparison(candidate_rate, status, expected):
    run = RunRecord(
        id="sample",
        recipe_name="fixture",
        route_id="fixture",
        options=RunOptions(dry_run=False),
        status=status,
        summary={
            "variants": {
                "baseline": {
                    "cost_per_acceptable_result_usd": 0.1,
                    "quality_pass_rate": 1.0,
                    "quality_unverified_routes": 0,
                },
                "candidate": {
                    "cost_per_acceptable_result_usd": 0.05,
                    "quality_pass_rate": candidate_rate,
                    "quality_unverified_routes": 0,
                },
            }
        },
    )
    _, note = _comparison(run)
    assert expected in note


def test_report_defaults_to_production_and_full_scope_is_explicit(tmp_path):
    from airoute.reports import write_report
    import json

    source = SourceRef(file="app.py", line=1)
    scan = ScanResult(
        project_root="/project",
        routes=[
            Route(id="prod", name="ProductionRoute", entrypoint=source),
            Route(id="test", name="TestOnlyRoute", entrypoint=source, scope="test"),
        ],
    )
    assert "ProductionRoute" in render_html(scan)
    assert "TestOnlyRoute" not in render_html(scan)
    assert "TestOnlyRoute" in render_html(scan, scope="all")
    assert "TestOnlyRoute" not in render_markdown(scan)
    assert "TestOnlyRoute" in render_markdown(scan, scope="all")
    path = write_report(scan, [], tmp_path / "full.json", "json")
    assert len(json.loads(path.read_text())["scan"]["routes"]) == 2


def test_reports_group_duplicate_input_contexts_and_keep_conditions():
    source = SourceRef(file="app.py", line=2)
    call = CallSite(
        id="first", source=source, callee="client.chat.completions.create", model="vendor/model"
    )
    second = call.model_copy(update={"id": "second", "conditions": ["fallback"]})
    gap = "A long shared root gap with source evidence."
    route = Route(
        id="route", name="route", entrypoint=source, calls=[call, second], unresolved=[gap, gap]
    )
    rendered = render_html(ScanResult(project_root="/project", routes=[route]))
    assert "2 path contexts" in rendered
    assert "fallback" in rendered
    assert rendered.count(gap) == 1
