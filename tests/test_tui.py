from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import Button, DataTable, Input, Select, TabbedContent, TextArea

from airoute.models import (
    CallSite,
    Finding,
    RequestInput,
    InputOption,
    PromptPart,
    Recipe,
    RecipeStep,
    Route,
    ScanResult,
    SourceRef,
    TestCase,
)
from airoute.tui import AirouteApp, RecipeEditor, RunConfig, safe_source


def make_scan(project: Path) -> ScanResult:
    (project / "service.py").write_text(
        'def summarize(text):\n    return client.chat.completions.create(model="example/model", messages=text)\n\ndef classify(text):\n    return gateway.decide(text)\n'
    )
    source = SourceRef(file="service.py", line=1, end_line=2, symbol="summarize")
    route = Route(
        id="summary",
        name="summarize",
        entrypoint=source,
        calls=[
            CallSite(
                id="summary-1",
                source=source,
                callee="client.chat.completions.create",
                model="example/model",
                prompts=[PromptPart(role="user", template="Summarize {{input.document}}")],
            )
        ],
        findings=[
            Finding(
                id="long-context",
                rule_id="context-growth",
                title="Context has no visible bound",
                description="The entire input reaches the model.",
                recommendation="Compare selective retrieval on long cases.",
                source=source,
            )
        ],
    )
    second = Route(
        id="decision",
        name="classify",
        entrypoint=SourceRef(file="service.py", line=4),
        calls=[
            CallSite(
                id="decision-1",
                source=SourceRef(file="service.py", line=5),
                callee="gateway.decide",
                kind="decision",
            )
        ],
    )
    return ScanResult(project_root=str(project), files_scanned=1, routes=[route, second])


def recipe() -> Recipe:
    return Recipe(
        name="summary",
        route_id="summary",
        steps=[
            RecipeStep(
                id="summarize",
                request={"messages": [{"role": "user", "content": "{{input.document}}"}]},
            )
        ],
        cases=[TestCase(id="normal", name="Normal", variables={"document": "A short example"})],
    )


@pytest.mark.asyncio
async def test_route_navigation_search_and_inspection(tmp_path: Path):
    app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
    async with app.run_test(size=(120, 38)) as pilot:
        await pilot.pause()
        assert app.selected_route.name == "summarize"
        await pilot.press("down")
        await pilot.pause()
        assert app.selected_route.name == "classify"
        await pilot.press("slash")
        await pilot.press(*list("summarize"))
        await pilot.pause()
        assert app.query_one("#route-table", DataTable).row_count == 1
        assert app.selected_route.name == "summarize"
        app.query_one("#route-table", DataTable).focus()
        await pilot.press("4")
        await pilot.pause()
        assert app.query_one("#inspector-tabs", TabbedContent).active == "prompts"
        assert "{{input.document}}" in app.query_one("#prompt-content", TextArea).text
        await pilot.press("5")
        await pilot.pause()
        assert app.query_one("#inspector-tabs", TabbedContent).active == "findings"


@pytest.mark.asyncio
async def test_inputs_scope_and_gap_navigation_in_narrow_view(tmp_path: Path):
    scan = make_scan(tmp_path)
    scan.routes[1].scope = "test"
    scan.routes[0].calls[0].inputs = [
        RequestInput(
            field="model",
            origin="request",
            input_keys=["choice"],
            completeness="finite",
            options=[
                InputOption(input_value="fast", value="vendor/small"),
                InputOption(input_value="deep", value="vendor/large"),
            ],
        )
    ]
    scan.routes[0].unresolved = ["Supply an explicit baseline model."]
    state = tmp_path / "external"
    app = AirouteApp(tmp_path, initial_scan=scan, state_dir=state)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.query_one("#route-table", DataTable).row_count == 1
        await pilot.press("6")
        await pilot.pause()
        assert app.query_one("#inspector-tabs", TabbedContent).active == "inputs"
        detail = app.query_one("#inputs-content", TextArea).text
        assert "choice" in detail and "vendor/small" in detail and "vendor/large" in detail
        await pilot.press("7")
        await pilot.pause()
        assert "explicit baseline" in app.query_one("#gaps-content", TextArea).text
        app.query_one("#route-scope", Select).value = "test"
        await pilot.pause()
        assert app.selected_route.scope == "test"
    assert not (tmp_path / ".airoute").exists()


@pytest.mark.asyncio
async def test_recipe_editor_validates_and_saves_user_edits(tmp_path: Path):
    app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
    app.recipes["summary"] = recipe()
    async with app.run_test(size=(120, 38)) as pilot:
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        assert isinstance(app.screen, RecipeEditor)
        area = app.screen.query_one("#recipe-editor", TextArea)
        area.load_text("{broken")
        app.screen.action_save()
        await pilot.pause()
        assert isinstance(app.screen, RecipeEditor)
        changed = recipe().model_copy(update={"name": "Reviewed summary"})
        area.load_text(changed.model_dump_json(indent=2))
        app.screen.action_save()
        await pilot.pause()
        assert not isinstance(app.screen, RecipeEditor)
        assert app.store.load_recipe("summary").name == "Reviewed summary"


@pytest.mark.asyncio
async def test_live_execution_requires_key_and_explicit_action(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
    app.recipes["summary"] = recipe()
    async with app.run_test(size=(100, 34)) as pilot:
        await pilot.pause()
        await pilot.press("t")
        await pilot.pause()
        assert isinstance(app.screen, RunConfig)
        assert app.screen.query_one("#run-live", Button).disabled
        app.screen.query_one("#run-budget", Input).value = "-1"
        app.screen.submit(live=False)
        await pilot.pause()
        assert isinstance(app.screen, RunConfig)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, RunConfig)


@pytest.mark.asyncio
async def test_minimum_terminal_size_and_help(tmp_path: Path):
    app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert app.query_one("#route-table", DataTable).size.height >= 3
        assert app.query_one("#inspector-tabs", TabbedContent).size.width >= 45
        app.action_help()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.selected_route is not None


def test_source_inspector_does_not_escape_or_show_keys(tmp_path: Path):
    external = tmp_path.parent / "outside_tui_test.py"
    external.write_text("private = True\n")
    assert "unavailable" in safe_source(tmp_path, "../outside_tui_test.py", 1)[0]
    source = tmp_path / "secret.py"
    source.write_text('API_KEY = "sk-or-v1-' + "x" * 40 + '"\n')
    shown, _ = safe_source(tmp_path, "secret.py", 1)
    assert "[REDACTED]" in shown and "x" * 40 not in shown
    link = tmp_path / "linked.py"
    link.symlink_to(source)
    assert "symlink" in safe_source(tmp_path, "linked.py", 1)[0]


@pytest.mark.asyncio
async def test_local_preview_persists_results_without_network(tmp_path: Path, monkeypatch):
    import httpx
    from airoute.tui import RunResults

    async def forbidden_request(*args, **kwargs):
        raise AssertionError("A local preview must not send network requests")

    monkeypatch.setattr(httpx.AsyncClient, "request", forbidden_request)
    app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
    app.recipes["summary"] = recipe()
    async with app.run_test(size=(120, 38)) as pilot:
        await pilot.pause()
        await pilot.press("t")
        await pilot.pause()
        await pilot.click("#run-preview")
        for _ in range(20):
            await pilot.pause(0.05)
            if isinstance(app.screen, RunResults):
                break
        assert isinstance(app.screen, RunResults)
        runs = app.store.list_runs()
        assert len(runs) == 1
        assert runs[0].options.dry_run
        assert all(metric.cost_usd is None for metric in runs[0].requests)
        assert runs[0].status not in {"error"}


@pytest.mark.asyncio
async def test_report_export_and_unmatched_search_are_honest(tmp_path: Path):
    app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
    async with app.run_test(size=(120, 38)) as pilot:
        await pilot.pause()
        await pilot.press("e")
        await pilot.pause()
        assert (tmp_path / ".airoute" / "reports" / "audit.html").is_file()
        app.query_one("#route-search", Input).value = "does-not-exist"
        await pilot.pause()
        assert app.selected_route is None
        assert app.query_one("#prompt-content", TextArea).text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("force_cancel", [False, True])
async def test_live_stop_preserves_measured_or_unconfirmed_ledger(
    tmp_path: Path, monkeypatch, force_cancel: bool
):
    import asyncio
    import json
    import httpx
    import airoute.runner as runner_module
    from airoute import DEFAULT_MODEL
    from airoute.openrouter import OpenRouterClient
    from airoute.tui import RunProgress, RunResults
    from textual.widgets import Checkbox

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key-never-sent-to-network")
    entered = asyncio.Event()
    release = asyncio.Event()
    paid_requests = []

    async def respond(request: httpx.Request):
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": DEFAULT_MODEL,
                            "architecture": {
                                "input_modalities": ["text"],
                                "output_modalities": ["text"],
                            },
                            "context_length": 32768,
                            "supported_parameters": ["max_tokens"],
                        }
                    ]
                },
            )
        if request.url.path.endswith("/endpoints"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "endpoints": [
                            {
                                "provider_name": "fixture-provider",
                                "pricing": {
                                    "prompt": "0.000001",
                                    "completion": "0.000001",
                                    "request": "0",
                                },
                                "supported_parameters": ["max_tokens"],
                            }
                        ]
                    }
                },
            )
        if request.method == "POST":
            paid_requests.append(json.loads(request.content))
            entered.set()
            await release.wait()
            return httpx.Response(
                200,
                json={
                    "id": "gen-fixture",
                    "model": DEFAULT_MODEL,
                    "provider": "fixture-provider",
                    "choices": [{"message": {"content": "4"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2, "cost": 0.002},
                },
            )
        raise AssertionError(f"Unexpected mock HTTP call: {request.method} {request.url}")

    original_run = runner_module.run_recipe
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        router = OpenRouterClient("fixture-key", http_client=http)

        async def injected_run(recipe, options, **kwargs):
            return await original_run(recipe, options, client=router, **kwargs)

        monkeypatch.setattr(runner_module, "run_recipe", injected_run)
        app = AirouteApp(tmp_path, initial_scan=make_scan(tmp_path))
        app.recipes["summary"] = recipe()
        async with app.run_test(size=(120, 38)) as pilot:
            await pilot.pause()
            await pilot.press("t")
            await pilot.pause()
            app.screen.query_one("#run-repeats", Input).value = "5"
            app.screen.query_one("#run-compare", Checkbox).value = False
            await pilot.click("#run-live")
            await asyncio.wait_for(entered.wait(), timeout=3)
            await pilot.pause()
            assert isinstance(app.screen, RunProgress)
            snapshots = app.store.list_runs()
            assert len(snapshots) == 1 and snapshots[0].status == "running"
            assert snapshots[0].summary["in_flight"] is True
            assert snapshots[0].recipe_snapshot is not None
            await pilot.press("escape", "q")
            await pilot.pause()
            assert isinstance(app.screen, RunProgress)
            await pilot.click("#run-stop")
            await pilot.pause()
            assert app.screen.stop_requested is True
            if force_cancel:
                await pilot.pause(0.4)  # Let the button release its native click debounce.
                await pilot.click("#run-stop")
            else:
                release.set()
            for _ in range(30):
                await pilot.pause(0.05)
                if isinstance(app.screen, RunResults):
                    break
            assert isinstance(app.screen, RunResults)
            saved = app.store.list_runs()
            assert len(saved) == 1  # Final record replaces the partial ledger.
            assert len(paid_requests) == 1  # No additional repeat after Stop.
            assert len(saved[0].requests) == 1
            assert saved[0].recipe_snapshot is not None
            if force_cancel:
                assert saved[0].status == "cancelled"
                assert saved[0].requests[0].cost_usd is None
                assert saved[0].summary["total_cost_usd"] is None
            else:
                assert saved[0].status == "stopped"
                assert saved[0].requests[0].cost_usd == 0.002
                assert saved[0].summary["total_cost_usd"] == 0.002
            release.set()


def test_actual_demo_at_100_columns_honors_no_color(tmp_path: Path):
    # Textual consumes NO_COLOR when constructing an App. A fresh interpreter
    # exercises real launch behavior independently of earlier headless apps.
    import os
    import subprocess
    import sys
    import textwrap
    from airoute.cli import create_demo_project

    project = create_demo_project(tmp_path / "demo")
    script = textwrap.dedent("""
        import asyncio, sys
        from rich.segment import Segment
        from textual.color import Color
        from textual.widgets import TabbedContent
        from airoute.tui import AirouteApp, SafeMonochrome

        async def check():
            app = AirouteApp(sys.argv[1], demo=True)
            async with app.run_test(size=(100, 32)) as pilot:
                await asyncio.wait_for(app.workers.wait_for_complete(), timeout=10)
                await pilot.pause()
                assert app.no_color is True
                assert app.scan is not None and app.scan.routes
                await pilot.press("down", "5")
                await pilot.pause()
                assert app.query_one("#inspector-tabs", TabbedContent).active == "findings"
                monochrome = next(item for item in app.get_line_filters() if isinstance(item, SafeMonochrome))
                converted = monochrome.apply([Segment(" ", None)], Color.parse("#11181b"))
                assert converted[0].text == " " and converted[0].style is not None

        asyncio.run(check())
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, str(project)],
        env={**os.environ, "NO_COLOR": "1"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 38), (80, 24)])
async def test_route_cursor_and_detail_keep_same_identity(tmp_path, size):
    scan = make_scan(tmp_path)
    third = scan.routes[1].model_copy(deep=True)
    third.id, third.name, third.scope = "test-route", "test route", "test"
    scan.routes.append(third)
    app = AirouteApp(tmp_path, initial_scan=scan)
    async with app.run_test(size=size) as pilot:
        table = app.query_one("#route-table", DataTable)

        def aligned():
            row_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
            assert row_key == app.selected_route.id

        await pilot.pause()
        aligned()
        app.select_route(scan.routes[1])
        await pilot.pause()
        aligned()
        table.focus()
        await pilot.press("up")
        await pilot.pause()
        aligned()
        await pilot.press("down")
        await pilot.pause()
        aligned()
        app.query_one("#route-scope", Select).value = "test"
        app.query_one("#route-search", Input).value = "test"
        await pilot.pause()
        aligned()
        assert app.selected_route.id == "test-route"
        app.query_one("#route-scope", Select).value = "production"
        app.query_one("#route-search", Input).value = ""
        await pilot.pause()
        aligned()
