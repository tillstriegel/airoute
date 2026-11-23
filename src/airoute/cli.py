"""One command surface for interactive work and scriptable audits."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from importlib import metadata, resources
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from airoute import DEFAULT_MODEL, __version__
from airoute.models import Route, RunOptions, ScanResult
from airoute.reports import number, write_report
from airoute.storage import ProjectStore
from airoute.presentation import digest, grouped_findings, input_summary, SEVERITY

app = typer.Typer(
    name="airoute",
    help="Follow the cost of intelligence. Audit AI routes, plan isolated tests, and compare evidence.",
    no_args_is_help=False,
    pretty_exceptions_enable=False,
)
console = Console()
PathOption = Annotated[
    Path,
    typer.Option(
        "--path", "-p", help="Project directory.", exists=True, file_okay=False, resolve_path=True
    ),
]
StateOption = Annotated[
    Path | None,
    typer.Option(
        "--state-dir",
        help="Keep all audit records outside the audited project. Use a separate directory per project.",
    ),
]


def fail(message: str, code: int = 1) -> None:
    console.print(Text("airoute · " + message, style="red"))
    raise typer.Exit(code)


def _version(value: bool) -> None:
    if value:
        console.print(f"airoute {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version, is_eager=True, help="Show the installed version."
        ),
    ] = False,
):
    if ctx.invoked_subcommand is None:
        if sys.stdin.isatty() and sys.stdout.isatty():
            tui(Path.cwd())
        else:
            console.print(ctx.get_help())


def _scan(
    path: Path, *, refresh: bool = False, use_cache: bool = True, state_dir: Path | None = None
) -> ScanResult:
    store = ProjectStore(path, state_dir)
    if not refresh:
        previous = store.load_scan()
        if previous is not None and previous.schema_version >= 7:
            return previous
    from airoute.scanner import scan_project

    result = scan_project(
        path,
        use_cache=use_cache,
        state_dir=state_dir,
        on_progress=lambda message: (
            Console(stderr=True).print(Text(message, style="dim")) if sys.stderr.isatty() else None
        ),
    )
    store.save_scan(result)
    return result


def resolve_route(scan: ScanResult, query: str) -> Route:
    exact = [route for route in scan.routes if query in (route.id, route.name)]
    candidates = exact or [
        route
        for route in scan.routes
        if query.casefold() in (route.name + " " + route.id).casefold()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(
            f"Route '{query}' was not found. Run 'airoute scan' to list discovered routes."
        )
    raise ValueError(
        "Route name is ambiguous. Use an ID: " + ", ".join(route.id for route in candidates)
    )


def print_scan(scan: ScanResult, scope: str = "all") -> None:
    summary = digest(scan)
    inventory = summary["boundaries"]
    console.print(
        Panel.fit(
            Text(
                f"Provider boundaries: {inventory.get('production', 0)} production · {inventory.get('test', 0)} test · {inventory.get('development', 0)} development\nAll scopes: {len(scan.routes)} possible routes · {summary['issues']} grouped issues · {summary['analysis_gaps']} finding gaps · {summary['bounded_routes']} bounded routes\n{scan.files_scanned} source files · {scan.files_cached} cached · no production measurements",
                style="bold",
            ),
            title="[green]airoute / scan[/green]",
            border_style="dim",
        )
    )
    console.print(
        Text(
            f"Showing {scope} routes, ordered by actionable severity. Use --scope all for the full inventory.",
            style="dim",
        )
    )
    table = Table(box=None, expand=True, padding=(0, 1))
    for heading in [
        "Route / ID",
        "Scope",
        "Calls",
        "Issues",
        "Model / request control",
        "Entry point",
    ]:
        table.add_column(heading, style="" if heading != "Entry point" else "dim")
    routes = sorted(
        scan.routes,
        key=lambda route: (
            min((SEVERITY[f.severity] for f in route.findings if f.category != "gap"), default=4),
            route.entrypoint.file,
            route.entrypoint.line,
        ),
    )
    for route in routes:
        if scope != "all" and route.scope != scope:
            continue
        models = list(
            dict.fromkeys(
                input_summary(item)
                for call in route.calls
                for item in call.inputs
                if item.field == "model"
            )
        )
        table.add_row(
            Text(route.name + "\n" + route.id),
            route.scope,
            str(len(route.calls)),
            str(sum(f.category != "gap" for f in grouped_findings(route))),
            Text(
                "; ".join(models[:2])
                + (f"; +{len(models) - 2} more (trace)" if len(models) > 2 else "")
                or "unknown"
            ),
            Text(f"{route.entrypoint.file}:{route.entrypoint.line}"),
        )
    console.print(table)
    components = [c for c in scan.prompt_components if scope == "all" or c.scope == scope]
    console.print(Text(
        f"Source prompt components: {len(components)} records (fragments, data and order; overlapping, not additive). "
        "Use airoute prompts for sources and sizes; --full for text.", style="dim"
    ))
    for finding in [
        item
        for item in grouped_findings(scan)
        if item.category != "gap"
        and (
            scope == "all"
            or any(context["scope"] == scope for context in item.details["affected_routes"])
        )
    ][:5]:
        console.print(
            Text(
                f"{finding.severity.upper()} / {finding.category} · {finding.title} · {len(finding.details['affected_routes'])} route contexts"
            )
        )
    if not scan.routes:
        console.print(
            "No supported AI call patterns found. Inspect coverage before treating this as a clean audit.",
            style="yellow",
        )
    for warning in scan.warnings:
        console.print(Text("• " + warning, style="yellow"))


@app.command()
def scan(
    path: Annotated[
        Path, typer.Argument(help="Codebase to audit.", exists=True, file_okay=False)
    ] = Path("."),
    state_dir: StateOption = None,
    scope: Annotated[
        str,
        typer.Option(
            help="Route scope: production, test, development, or all. JSON always includes the complete inventory."
        ),
    ] = "production",
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the complete scan as JSON.")
    ] = False,
    no_cache: Annotated[bool, typer.Option(help="Reparse every source file.")] = False,
    fail_on: Annotated[
        str | None,
        typer.Option(help="CI exit 3 for findings at this severity or above: high, medium, low."),
    ] = None,
):
    """Read source, trace AI calls, and run deterministic efficiency rules."""
    if fail_on not in (None, "high", "medium", "low"):
        fail("--fail-on must be high, medium, or low.", 2)
    if scope not in {"production", "test", "development", "all"}:
        fail("--scope must be production, test, development, or all.", 2)
    try:
        result = _scan(path, refresh=True, use_cache=not no_cache, state_dir=state_dir)
        if json_output:
            typer.echo(result.model_dump_json(indent=2))
        else:
            print_scan(result, scope)
        levels = {"high": 0, "medium": 1, "low": 2, "info": 3}
        if fail_on and any(
            levels[f.severity] <= levels[fail_on] and f.category != "gap"
            for route in result.routes
            if scope == "all" or route.scope == scope
            for f in route.findings
        ):
            raise typer.Exit(3)
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command()
def trace(
    route: str,
    path: PathOption = Path("."),
    state_dir: StateOption = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Inspect the call chain, model settings, source evidence, and gaps."""
    try:
        selected = resolve_route(_scan(path, state_dir=state_dir), route)
        if json_output:
            typer.echo(selected.model_dump_json(indent=2))
            return
        tree = Tree(Text(selected.name, style="bold green"))
        tree.add(
            Text(
                f"{selected.entrypoint.file}:{selected.entrypoint.line} · {selected.confidence} confidence",
                style="dim",
            )
        )
        for call in selected.calls:
            branch = tree.add(Text(f"{call.id} · {call.kind} · {call.model or 'model unresolved'}"))
            branch.add(Text(f"{call.source.file}:{call.source.line}  {call.callee}", style="dim"))
            if call.depends_on:
                branch.add(Text("Depends on: " + ", ".join(call.depends_on)))
            for condition in call.conditions:
                branch.add(Text("Condition: " + condition, style="yellow"))
            for item in call.inputs:
                field = branch.add(Text(item.field + " · " + input_summary(item)))
                field.add(
                    Text(
                        f"Default: {json.dumps(item.default, ensure_ascii=False)} · {item.completeness} set"
                    )
                )
                for option in item.options:
                    field.add(Text(json.dumps(option.model_dump(), ensure_ascii=False)))
                for ref in item.sources:
                    field.add(Text(f"Evidence: {ref.file}:{ref.line} {ref.symbol}", style="dim"))
                for evidence in item.evidence:
                    field.add(Text(evidence, style="dim"))
        for gap in selected.unresolved:
            tree.add(Text("Unresolved · " + gap, style="yellow"))
        console.print(tree)
        for finding in selected.findings:
            console.print(
                Text(
                    f"\n{finding.severity.upper()} / {finding.evidence} · {finding.title}",
                    style="bold",
                )
            )
            console.print(Text(finding.description))
            console.print(Text("Change: " + finding.recommendation, style="green"))
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command()
def prompts(
    path: PathOption = Path("."),
    state_dir: StateOption = None,
    scope: Annotated[str, typer.Option(help="production, test, development, or all")] = "production",
    route: Annotated[str | None, typer.Option(help="Restrict to evidenced construction paths")] = None,
    full: Annotated[bool, typer.Option(help="Show full retained source text")] = False,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Inspect source prompt components, including declarations with unconfirmed usage."""
    try:
        if scope not in {"production", "test", "development", "all"}:
            raise ValueError("Scope must be production, test, development, or all.")
        scan = _scan(path, state_dir=state_dir)
        selected = resolve_route(scan, route) if route else None
        components = [c for c in scan.prompt_components if (scope == "all" or c.scope == scope)
                      and (selected is None or any(selected.id in u.route_ids for u in c.uses))]
        if json_output:
            typer.echo(json.dumps([c.model_dump() for c in components], ensure_ascii=False, indent=2))
        elif full:
            from airoute._prompt_components import component_text

            console.print(Text(component_text(components)))
        else:
            console.print(Text("Source components · retained characters, not tokens. "
                               "Variants, fragments and schemas overlap; do not sum."))
            table = Table("Chars", "Kind / role", "Text", "Source", "Construction paths")
            for c in components:
                paths = {rid for use in c.uses for rid in use.route_ids}
                size = str(c.char_count) + (f" ({c.literal_char_count} literal)" if c.extraction == "source_scaffold" else "")
                table.add_row(size, c.kind + " / " + (c.role or "tool/template"),
                              Text(" ".join(c.template.split())[:90]),
                              Text(f"{c.source.file}:{c.source.line}"),
                              str(len(paths)) if paths else "usage unconfirmed")
            console.print(table)
            console.print(Text("Construction paths do not prove payload membership. Use --full for text and conditions."))
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command()
def discover(
    path: Annotated[Path, typer.Argument(help="Project directory.")],
    files: Annotated[list[str], typer.Option("--file", help="Relative source file. Repeat to add files.")],
    execute: Annotated[bool, typer.Option(help="Send the selected sanitized source to OpenRouter.")] = False,
    budget: Annotated[str | None, typer.Option(help="USD local reservation limit for execution.")] = None,
    model: Annotated[str | None, typer.Option(help="Exact OpenRouter model catalog ID for execution.")] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Preview source for optional OpenRouter-assisted discovery of potential AI calls."""
    from airoute.discovery import DiscoveryError, discover_source, execution_inputs, select_source

    try:
        inputs = execution_inputs(model, budget) if execute else None
        selected = select_source(path, files)
        result = {"status": "preview", "files": [file.coverage() for file in selected]}
        if inputs is not None:
            result.update(asyncio.run(discover_source(selected, *inputs)), status="completed")
    except DiscoveryError as error:
        typer.echo(f"airoute · {error}", err=True)
        raise typer.Exit(2) from None

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        return
    if execute:
        typer.echo(f"Discovery with {result['model']}")
    else:
        typer.echo("Discovery preview. No source sent.")
    for file in result["files"]:
        scope = f"lines 1–{file['line_end']}" if file["line_end"] else "no lines"
        typer.echo(f"  {file['file']} · {scope} · {file['source_bytes']} UTF-8 source bytes")
    if execute:
        typer.echo(f"Local reservation {result['reservation_usd']} USD")
        if "provider_reported_cost_usd" in result:
            typer.echo(f"Provider-reported cost {result['provider_reported_cost_usd']} USD")
        hypotheses = result["hypotheses"]
        typer.echo(f"{len(hypotheses)} unverified hypotheses")
        for item in hypotheses:
            typer.echo(f"  {item['file']}:{item['line']} · Unverified · {item['reason']}")


@app.command()
def plan(
    route: str,
    path: PathOption = Path("."),
    state_dir: StateOption = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Also save the recipe at this path.")
    ] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Create an editable synthetic test recipe. No network or model calls."""
    from airoute.planner import build_recipe

    try:
        scan_result = _scan(path, state_dir=state_dir)
        recipe = build_recipe(resolve_route(scan_result, route), scan_result)
        saved = ProjectStore(path, state_dir).save_recipe(recipe)
        if output:
            if output.is_symlink():
                raise ValueError("Refusing a symlinked recipe output.")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(recipe.model_dump_json(indent=2) + "\n", encoding="utf-8")
            saved = output
        if json_output:
            typer.echo(recipe.model_dump_json(indent=2))
        else:
            console.print(Text(f"Recipe saved: {saved}", style="green"))
            console.print(
                f"{len(recipe.steps)} steps · {len(recipe.cases)} cases · {len(recipe.unresolved)} unresolved items"
            )
            for gap in recipe.unresolved:
                console.print(Text("• " + gap, style="yellow"))
            console.print(
                "Review fixtures and add task-specific checks before drawing quality conclusions.",
                style="dim",
            )
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command(name="test")
def test_route(
    recipe: str,
    path: PathOption = Path("."),
    state_dir: StateOption = None,
    execute: Annotated[
        bool, typer.Option(help="Actually send requests to OpenRouter. Default is a local dry run.")
    ] = False,
    budget: Annotated[
        float | None,
        typer.Option(min=0.000001, max=10000, help="USD spending guard; required with --execute."),
    ] = None,
    model: Annotated[
        str | None, typer.Option(help=f"Candidate model; default {DEFAULT_MODEL}.")
    ] = None,
    compare_current: Annotated[
        bool, typer.Option(help="Also run the models recorded in the recipe as a baseline.")
    ] = False,
    repeats: Annotated[int, typer.Option(min=1, max=100)] = 1,
    max_output_tokens: Annotated[int, typer.Option(min=1, max=131072)] = 512,
    provider: Annotated[
        str | None, typer.Option(help="Pin a provider for a controlled comparison.")
    ] = None,
    reasoning_effort: Annotated[
        str | None, typer.Option(help="Reasoning effort, validated against endpoint support.")
    ] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Preview or execute an isolated recipe; the application stays stopped."""
    from airoute.runner import run_recipe

    if execute and budget is None:
        fail("Live execution requires an explicit --budget in USD.", 2)
    if execute and not os.environ.get("OPENROUTER_API_KEY"):
        fail(
            "Set OPENROUTER_API_KEY in your shell before live tests. Never put credentials in recipes.",
            2,
        )
    try:
        store = ProjectStore(path, state_dir)
        selected = store.load_recipe(recipe)
        options = RunOptions(
            model=model,
            compare_current=compare_current,
            repeats=repeats,
            budget_usd=budget if budget is not None else 1.0,
            max_output_tokens=max_output_tokens,
            provider=provider,
            reasoning_effort=reasoning_effort,
            dry_run=not execute,
        )

        def progress(event: dict):
            if not json_output and event.get("type") == "request_start":
                console.print(
                    Text(
                        "→ " + str(event.get("message") or event.get("step_id") or "request"),
                        style="dim",
                    )
                )

        record = asyncio.run(run_recipe(selected, options, on_event=progress))
        latest_scan = store.load_scan()
        if (
            latest_scan
            and selected.code_fingerprint
            and selected.code_fingerprint != latest_scan.fingerprint
        ):
            record.warnings.append(
                "This recipe was created from a different scan fingerprint. The experiment used its saved recipe snapshot; review it against current source before applying findings."
            )
        saved = store.save_run(record)
        if json_output:
            typer.echo(record.model_dump_json(indent=2))
        else:
            console.print(
                Text(
                    f"{record.status} · {'live experiment' if execute else 'dry run; no model requests'}",
                    style="bold green",
                )
            )
            _print_run(record)
            console.print(Text(f"Record: {saved}", style="dim"))
        if record.status not in ("completed", "dry_run"):
            raise typer.Exit(2)
        quality_rate = record.summary.get("quality_pass_rate")
        if quality_rate is not None and quality_rate < 1:
            raise typer.Exit(4)
    except (OSError, ValueError) as error:
        fail(str(error))


def _print_run(run) -> None:
    table = Table(box=None, padding=(0, 1))
    for header in ["Case / step", "Model", "Status", "USD", "In / out", "Cache read", "Latency"]:
        table.add_column(header)
    for item in run.requests:
        table.add_row(
            Text(item.case_id + " / " + item.step_id),
            Text(item.served_model or item.requested_model),
            item.status,
            number(item.cost_usd, 6),
            number(item.input_tokens, 0) + " / " + number(item.output_tokens, 0),
            number(item.cache_read_tokens, 0),
            number(item.latency_ms) + " ms",
        )
    console.print(table)
    console.print(
        Text(
            "Cost per acceptable result: "
            + number(run.summary.get("cost_per_acceptable_result_usd"), 6)
            + " USD"
        )
    )
    for warning in run.warnings:
        console.print(Text("• " + warning, style="yellow"))


@app.command()
def report(
    path: PathOption = Path("."),
    state_dir: StateOption = None,
    format: Annotated[str, typer.Option(help="html, md, or json.")] = "html",
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    scope: Annotated[
        str,
        typer.Option(
            help="production, test, development, or all. JSON always includes every scope."
        ),
    ] = "production",
):
    """Export source findings and experiments with evidence and uncertainty."""
    try:
        if scope not in {"production", "test", "development", "all"}:
            raise ValueError("--scope must be production, test, development, or all.")
        store = ProjectStore(path, state_dir)
        scan_result = _scan(path, state_dir=state_dir)
        ext = "md" if format == "markdown" else format
        if ext not in ("html", "md", "json"):
            raise ValueError("Report format must be html, md, or json.")
        target = output or store._directory("reports", create=True) / ("audit." + ext)
        saved = write_report(scan_result, store.list_runs(), target, format, scope=scope)
        console.print(Text(str(saved.resolve()), style="green"))
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command()
def models(
    search: Annotated[str, typer.Option(help="Filter model IDs and names.")] = "",
    modality: Annotated[
        str, typer.Option(help="all, text, image, decisions, embeddings, or rerank.")
    ] = "all",
    limit: Annotated[int, typer.Option(min=1, max=10000)] = 40,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """Browse the live OpenRouter catalog. No paid model requests."""
    from airoute.openrouter import OpenRouterClient

    async def fetch():
        async with OpenRouterClient() as client:
            return await client.list_models(refresh=True)

    try:
        records = asyncio.run(fetch())
        filtered = [
            m
            for m in records
            if search.casefold() in (str(m.get("id", "")) + " " + str(m.get("name", ""))).casefold()
            and (
                modality == "all"
                or modality in m.get("architecture", {}).get("output_modalities", [])
            )
        ]
        if json_output:
            typer.echo(json.dumps(filtered[:limit], indent=2))
            return
        table = Table(box=None)
        for header in ["Model", "Output", "Context", "Input / Output price"]:
            table.add_column(header)
        for model in filtered[:limit]:
            prices = model.get("pricing") or {}
            table.add_row(
                Text(str(model.get("id", ""))),
                Text(", ".join(model.get("architecture", {}).get("output_modalities", []))),
                str(model.get("context_length") or "—"),
                Text(str(prices.get("prompt", "—")) + " / " + str(prices.get("completion", "—"))),
            )
        console.print(table)
        console.print(
            f"{len(filtered)} matches. Prices shown as catalog USD per token where supplied; endpoint pricing can differ.",
            style="dim",
        )
    except Exception as error:
        fail(f"Could not read the model catalog: {type(error).__name__}: {error}")


@app.command()
def history(
    path: PathOption = Path("."),
    state_dir: StateOption = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
):
    """List stored experiment records."""
    try:
        runs = ProjectStore(path, state_dir).list_runs()
        if json_output:
            typer.echo(json.dumps([run.model_dump(mode="json") for run in runs], indent=2))
            return
        if not runs:
            console.print("No experiment records yet.", style="dim")
        for run in runs:
            console.print(
                Text(
                    f"{run.id}  {run.recipe_name}  {run.status}  {'dry run' if run.options.dry_run else 'live'}  ${number(run.summary.get('total_cost_usd'), 6)}"
                )
            )
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command()
def tui(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False)] = Path("."),
    state_dir: StateOption = None,
):
    """Open the interactive terminal workbench."""
    from airoute.tui import AirouteApp

    AirouteApp(path, state_dir=state_dir).run()


def create_demo_project(destination: Path | None = None) -> Path:
    target = destination or Path(tempfile.mkdtemp(prefix="airoute-demo-"))
    if target.exists() and any(target.iterdir()):
        raise ValueError("Choose an empty directory for the demo.")
    packaged = resources.files("airoute").joinpath("_demo")
    with resources.as_file(packaged) as source:
        if source.is_dir():
            shutil.copytree(
                source,
                target,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", ".airoute"),
            )
            return target
    source = Path(__file__).resolve().parents[2] / "examples" / "demo_app"
    if not source.is_dir():
        raise ValueError("Demo sources are missing from this installation.")
    shutil.copytree(
        source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", ".airoute")
    )
    return target


@app.command()
def demo(
    no_ui: Annotated[
        bool, typer.Option(help="Scan the demo and print results without a terminal UI.")
    ] = False,
    destination: Annotated[
        Path | None, typer.Option(help="Copy demo source to an empty directory.")
    ] = None,
):
    """Explore a realistic sample codebase. No API key or model spending."""
    try:
        project = create_demo_project(destination)
        if no_ui:
            print_scan(_scan(project, refresh=True))
            console.print(Text(f"Demo project: {project}", style="dim"))
        else:
            from airoute.tui import AirouteApp

            AirouteApp(project, demo=True).run()
    except (OSError, ValueError) as error:
        fail(str(error))


@app.command()
def doctor():
    """Check installation and credential presence without revealing secrets."""
    console.print(f"airoute {__version__} · Python {sys.version.split()[0]}")
    for package in ("textual", "tree-sitter", "httpx", "pydantic"):
        console.print(f"{package}: {metadata.version(package)}")
    console.print(
        "OpenRouter key: "
        + (
            "configured"
            if os.environ.get("OPENROUTER_API_KEY")
            else "not configured; offline audits and planning are available"
        )
    )
    console.print("Default text candidate: " + DEFAULT_MODEL)


if __name__ == "__main__":
    app()
