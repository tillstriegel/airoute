"""The interactive terminal workbench for AI Route Auditor.

Widgets only consume scanner recipes and measurements. Opening the interface never
imports the target project or starts an inference request.
"""

from __future__ import annotations

import asyncio
import json
import importlib.util
import os
import time
import statistics
import uuid
from pathlib import Path
from typing import Any, Iterable, Sequence

from rich.console import Group
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree
from textual import on, work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.color import Color
from textual.filter import LineFilter, Monochrome
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from airoute import DEFAULT_MODEL
from airoute.models import (
    Recipe,
    RequestMetric,
    Route,
    RunOptions,
    RunRecord,
    ScanResult,
    SourceRef,
)
from airoute.presentation import call_groups, digest, grouped_findings, input_summary, SEVERITY

INK = "#11181b"
PAPER = "#e7e4d9"
MUTED = "#8a9b9c"
MINT = "#a7d8bb"
COPPER = "#d7aa83"
RED = "#e89e91"
JSON_LANGUAGE = "json" if importlib.util.find_spec("tree_sitter_json") else None


class SafeMonochrome(Monochrome):
    """Accept Rich's legal unstyled blank segments before monochrome conversion.

    Textual 8.2's Monochrome filter assumes every segment has a Style, but
    cropped DataTable rows can contain style=None. This app-local filter keeps
    NO_COLOR behavior intact without modifying Textual or other applications.
    """

    def apply(self, segments: list[Segment], background: Color) -> list[Segment]:
        normalized = [
            Segment(text, style if style is not None else Style.null(), control)
            for text, style, control in segments
        ]
        return super().apply(normalized, background)


def number(value: float | int | None, digits: int = 0, suffix: str = "") -> str:
    """Missing measurements remain visibly unavailable."""
    return "—" if value is None else f"{value:,.{digits}f}{suffix}"


def money(value: float | None) -> str:
    return "—" if value is None else f"${value:.6f}"


def safe_source(
    project: Path, relative: str, line: int, end_line: int | None = None
) -> tuple[str, int]:
    """Bound source inspection to the audited project and never follow symlinks."""
    original = project / relative
    try:
        target = original.resolve()
        target.relative_to(project.resolve())
        if original.is_symlink() or any(
            p.is_symlink() for p in original.parents if p != project.parent
        ):
            return "Source inspection skipped: symlinked path.", 1
        if target.suffix not in {".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}:
            return "This source type is not displayed in the inspector.", 1
        if target.stat().st_size > 2_000_000:
            return "Source file exceeds the 2 MB inspector limit.", 1
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(0, line - 7)
        stop = min(len(lines), max(line + 20, (end_line or line) + 4), start + 160)
        text = "\n".join(lines[start:stop])
        # Share the scanner's redaction when supplied; otherwise avoid displaying
        # obvious credential assignments even in read-only local source previews.
        import re

        text = re.sub(
            r"(?i)((?:api[_-]?key|authorization|password|secret|access[_-]?token)\s*[:=]\s*)[\"'][^\"'\n]{8,}[\"']",
            r"\1'[REDACTED]'",
            text,
        )
        text = re.sub(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{16,}", "[REDACTED]", text)
        return text, start + 1
    except (OSError, ValueError):
        return "Source is unavailable or outside this project.", 1


def build_overview(route: Route) -> Group:
    lines: list[Any] = []
    sites = {}
    for call, contexts in call_groups(route, settings_only=True):
        sites.setdefault((call.source.file, call.source.line, call.callee), []).append(
            (call, contexts)
        )
    lines.append(Text("THE ROUTE", style=f"bold {MUTED}"))
    lines.append(
        Text(
            f"{route.scope.upper()} · {len(sites)} distinct calls / {len(route.calls)} possible contexts · {route.confidence} confidence",
            style=PAPER,
        )
    )
    lines.append(Text(""))
    for index, configurations in enumerate(list(sites.values())[:6], 1):
        representative = configurations[0][0]
        count = sum(len(contexts) for _, contexts in configurations)
        title = Text(f"{index:02}  {representative.kind.upper()} · ", style=f"bold {MINT}")
        title.append(
            f"{len(configurations)} "
            + ("path-specific configurations" if len(configurations) > 1 else "configuration")
            + f" / {count} contexts",
            style=PAPER,
        )
        lines += [
            title,
            Text(
                f"    {representative.source.file}:{representative.source.line} · {representative.callee}",
                style=MUTED,
            ),
        ]
        for call, contexts in configurations[:3]:
            model_input = next((item for item in call.inputs if item.field == "model"), None)
            label = input_summary(model_input) if model_input else call.model or "model unknown"
            lines.append(
                Text(
                    "    "
                    + label
                    + (" · may reach" if call.reachability == "may_reach" else "")
                    + f" · {len(contexts)} contexts",
                    style=COPPER if len(configurations) > 1 else PAPER,
                )
            )
            settings = {
                item.field: input_summary(item)
                for item in call.inputs
                if item.field
                in {
                    "max_tokens",
                    "max_output_tokens",
                    "temperature",
                    "reasoning_effort",
                    "reasoning",
                    "quality",
                    "size",
                    "n",
                }
            }
            for name in {
                "max_tokens",
                "max_output_tokens",
                "temperature",
                "reasoning_effort",
                "quality",
                "size",
                "n",
            }:
                if name not in settings and name in call.parameters:
                    value = call.parameters[name]
                    settings[name] = (
                        str(value)
                        if isinstance(value, (int, float, bool))
                        else "configured; inspect Inputs"
                    )
            if settings:
                lines.append(
                    Text(
                        "    "
                        + " · ".join(
                            f"{name}: {value}" for name, value in sorted(settings.items())
                        ),
                        style=MUTED,
                    )
                )
        if len(configurations) > 3:
            lines.append(
                Text(
                    f"    {len(configurations) - 3} more configurations · inspect Inputs / Trace",
                    style=MUTED,
                )
            )
        lines.append(Text(""))
    if len(sites) > 6:
        lines.append(
            Text(f"{len(sites) - 6} more distinct calls · inspect Trace and Inputs", style=MUTED)
        )
    issues = [item for item in grouped_findings(route) if item.category != "gap"]
    if issues:
        lines.append(Text("WORTH INVESTIGATING", style=f"bold {MUTED}"))
        for finding in issues[:4]:
            color = RED if finding.severity == "high" else COPPER
            lines.append(
                Text(
                    f"{finding.severity.upper()} / {finding.category} · {finding.title}",
                    style=color,
                )
            )
        lines.append(Text(""))
    unresolved = list(
        dict.fromkeys(route.unresolved + [item for call in route.calls for item in call.unresolved])
    )
    if unresolved:
        lines.append(Text("OPEN QUESTIONS", style=f"bold {COPPER}"))
        lines.append(
            Text(f"{len(unresolved)} analysis gaps · inspect Gaps (shortcut 7)", style=MUTED)
        )
    else:
        lines.append(Text("Visible request structure resolved from code.", style=MUTED))
    return Group(*lines)


def build_trace(route: Route) -> Group:
    root = Tree(Text(route.name, style=f"bold {PAPER}"), guide_style="#435354")
    root.add(Text(f"{route.entrypoint.file}:{route.entrypoint.line}", style=MUTED))
    for index, call in enumerate(route.calls, 1):
        call_label = Text(f"{index:02}  {call.kind}  ", style=MINT)
        call_label.append(call.model or "runtime model", style=PAPER)
        branch = root.add(call_label)
        branch.add(
            Text(
                f"{call.source.symbol or call.callee} · {call.source.file}:{call.source.line}",
                style=MUTED,
            )
        )
        if call.depends_on:
            branch.add(Text("depends on " + ", ".join(call.depends_on), style=MUTED))
        for condition in call.conditions:
            branch.add(Text("if " + condition, style=COPPER))
        if call.loop_depth:
            branch.add(
                Text(f"inside {call.loop_depth} loop(s) · repetition unresolved", style=COPPER)
            )
        for context in call.context_sources[:4]:
            branch.add(Text("context: " + context, style=MUTED))
        for unresolved in call.unresolved[:3]:
            branch.add(Text("? " + unresolved, style=COPPER))
    edges: list[Any] = [root]
    if route.edges:
        edges.extend([Text(""), Text("DISCOVERED LINKS", style=f"bold {MUTED}")])
        edges.append(
            Text(
                "Edge input keys show helper dependence; effective provider fields can remain unknown.",
                style=MUTED,
            )
        )
        seen = set()
        for edge in route.edges:
            signature = (
                edge.source,
                edge.target,
                edge.label,
                json.dumps(edge.input_keys, sort_keys=True),
            )
            if signature in seen:
                continue
            seen.add(signature)
            edges.append(
                Text(
                    f"{edge.source} → {edge.target}  ·  {edge.label} ({edge.confidence})",
                    style=MUTED,
                )
            )
            fields = {
                name: keys
                for name, keys in edge.input_keys.items()
                if keys and ("." not in name or name.endswith(".model"))
            }
            if fields:
                edges.append(
                    Text("  Input keys: " + json.dumps(fields, ensure_ascii=False), style=COPPER)
                )
    return Group(*edges)


def build_findings(route: Route) -> Group:
    findings = [item for item in grouped_findings(route) if item.category != "gap"]
    if not findings:
        return Group(
            Text("No deterministic findings on this route.", style=PAPER),
            Text("That is not a claim of optimal cost or quality.", style=MUTED),
        )
    lines: list[Any] = []
    for finding in findings:
        color = (
            RED if finding.severity == "high" else COPPER if finding.severity == "medium" else MINT
        )
        heading = Text(f"{finding.severity.upper()}  ", style=f"bold {color}")
        heading.append(finding.title, style=f"bold {PAPER}")
        lines.extend(
            [
                heading,
                Text(
                    f"{finding.category} · {finding.evidence} evidence · {finding.confidence} confidence · {finding.rule_id}",
                    style=MUTED,
                ),
                Text(""),
            ]
        )
        lines.append(Text(finding.description, style=PAPER))
        fix = Text("Try  ", style=MINT)
        fix.append(finding.recommendation, style=PAPER)
        lines.append(fix)
        if finding.source:
            lines.append(Text(f"{finding.source.file}:{finding.source.line}", style=MUTED))
        lines.extend([Text(""), Text("─" * 34, style="#334346"), Text("")])
    return Group(*lines)


def metric_table(run: RunRecord) -> Table:
    summary = run.summary
    table = Table.grid(padding=(0, 3), expand=True)
    table.add_column(style=MUTED)
    table.add_column(style=PAPER, justify="right")
    first_tokens = [m.ttft_ms for m in run.requests if m.ttft_ms is not None]
    speeds = [m.tokens_per_second for m in run.requests if m.tokens_per_second is not None]
    rows = [
        ("Status", run.status),
        ("Requests", str(summary.get("requests", len(run.requests)))),
        ("Billed cost", money(summary.get("total_cost_usd"))),
        ("Cost / acceptable result", money(summary.get("cost_per_acceptable_result_usd"))),
        ("Input tokens", number(summary.get("input_tokens"))),
        ("Output tokens", number(summary.get("output_tokens"))),
        ("Reasoning tokens", number(summary.get("reasoning_tokens"))),
        ("Cache read tokens", number(summary.get("cache_read_tokens"))),
        ("Cache write tokens", number(summary.get("cache_write_tokens"))),
        (
            "Token cache hit rate",
            number(
                summary.get("cache_hit_rate") * 100
                if summary.get("cache_hit_rate") is not None
                else None,
                1,
                "%",
            ),
        ),
        ("Median latency", number(summary.get("median_latency_ms"), 0, " ms")),
        (
            "Median first visible output",
            number(statistics.median(first_tokens) if first_tokens else None, 0, " ms"),
        ),
        (
            "Median generation speed",
            number(statistics.median(speeds) if speeds else None, 1, " tokens/s"),
        ),
        ("Requested reasoning effort", run.options.reasoning_effort or "route / provider setting"),
        ("Tail latency · p95", number(summary.get("p95_latency_ms"), 0, " ms")),
        ("Acceptable routes", number(summary.get("acceptable_routes"))),
        (
            "Quality pass rate",
            number(
                summary.get("quality_pass_rate") * 100
                if summary.get("quality_pass_rate") is not None
                else None,
                1,
                "%",
            ),
        ),
    ]
    for key, value in rows:
        table.add_row(key, value)
    return table


def comparison_table(run: RunRecord) -> Group:
    variants = run.summary.get("variants", {})
    table = Table(
        show_header=True, header_style=f"bold {PAPER}", box=None, padding=(0, 2), expand=True
    )
    table.add_column("Measure", style=MUTED)
    table.add_column("Baseline", justify="right", style=PAPER)
    table.add_column("Candidate", justify="right", style=MINT)

    def value(variant: str, key: str, kind: str = "number") -> str:
        result = variants.get(variant, {}).get(key)
        if kind == "money":
            return money(result)
        if kind == "percent":
            return number(result * 100 if result is not None else None, 1, "%")
        if kind == "ms":
            return number(result, 0, " ms")
        return number(result)

    for label, key, kind in [
        ("Cost / acceptable result", "cost_per_acceptable_result_usd", "money"),
        ("Total billed cost", "total_cost_usd", "money"),
        ("Quality pass rate", "quality_pass_rate", "percent"),
        ("Completed routes", "completed_routes", "number"),
        ("Acceptable routes", "acceptable_routes", "number"),
        ("Quality unverified", "quality_unverified_routes", "number"),
        ("Input tokens", "input_tokens", "number"),
        ("Output tokens", "output_tokens", "number"),
        ("Reasoning tokens", "reasoning_tokens", "number"),
        ("Cache read tokens", "cache_read_tokens", "number"),
        ("Cache write tokens", "cache_write_tokens", "number"),
        ("Cache hit rate", "cache_hit_rate", "percent"),
        ("Median latency", "median_latency_ms", "ms"),
        ("Failures", "failed_requests", "number"),
    ]:
        table.add_row(label, value("baseline", key, kind), value("candidate", key, kind))
    models = []
    for variant in ("baseline", "candidate"):
        names = sorted(
            {
                metric.served_model or metric.requested_model
                for metric in run.requests
                if metric.variant == variant
            }
        )
        models.append(
            Text(variant.capitalize() + ": " + (", ".join(names) or "unavailable"), style=MUTED)
        )
    return Group(
        table,
        Text(""),
        *models,
        Text(""),
        Text(
            "Compare the same completed cases before choosing a model. A dash means unavailable.",
            style=MUTED,
        ),
    )


class HelpScreen(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog help-dialog"):
            yield Label("A quieter way to follow AI work.", classes="dialog-title")
            yield Static("Read the code. Follow the route. Test an idea.", classes="muted")
            with VerticalScroll(classes="dialog-body"):
                yield Static(
                    Group(
                        Text("NAVIGATION", style=f"bold {MINT}"),
                        Text(
                            "↑ ↓ / j k   Select a route\n/              Search routes\n1–5            Inspector tabs\nTab            Move between controls\nCtrl+P         Command palette",
                            style=PAPER,
                        ),
                        Text(""),
                        Text("WORKFLOW", style=f"bold {MINT}"),
                        Text(
                            "p   Build / edit the selected recipe\nt   Configure a local preview or live test\nm   Browse the OpenRouter model catalog\nh   Inspect saved experiments\nn   Read scan coverage notes\ne   Export an HTML report\nr   Rescan changed files\nq   Quit",
                            style=PAPER,
                        ),
                        Text(""),
                        Text("EVIDENCE", style=f"bold {MINT}"),
                        Text(
                            "Code findings, assumptions and live measurements stay separate.\nA dash means unavailable; it never means zero.\nSynthetic quality checks are proposals until reviewed.\nOpening airoute does not start the audited application.\nOnly Run live sends paid inference requests.",
                            style=MUTED,
                        ),
                    )
                )
            yield Button("Back to the routes", id="close-help", variant="primary")

    @on(Button.Pressed, "#close-help")
    def close_help(self) -> None:
        self.dismiss(None)


class ScanNotes(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "Back")]

    def __init__(self, scan: ScanResult) -> None:
        super().__init__()
        self.scan = scan

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog help-dialog"):
            yield Label("Scan coverage", classes="dialog-title")
            yield Static(
                f"{self.scan.files_scanned} files scanned · {self.scan.files_cached} reused · {self.scan.files_skipped} skipped",
                classes="muted",
            )
            with VerticalScroll(classes="dialog-body"):
                yield Static(
                    Group(*(Text("• " + note, style=COPPER) for note in self.scan.warnings))
                    if self.scan.warnings
                    else Text("No parser warnings were recorded.", style=MUTED)
                )
                yield Static(Text("\nCOVERAGE DETAILS\n", style=f"bold {MUTED}"))
                yield Static(
                    Text(json.dumps(self.scan.coverage, indent=2, ensure_ascii=False), style=PAPER)
                )
            yield Button("Back to the routes", id="notes-close", variant="primary")

    @on(Button.Pressed, "#notes-close")
    def close_notes(self) -> None:
        self.dismiss(None)


class RecipeEditor(ModalScreen[Recipe | None]):
    BINDINGS = [("escape", "cancel", "Cancel"), ("ctrl+s", "save", "Save recipe")]

    def __init__(self, recipe: Recipe) -> None:
        super().__init__()
        self.recipe = recipe

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog recipe-dialog"):
            yield Label("Shape the experiment", classes="dialog-title")
            yield Static(
                "Edit inputs, request steps and quality checks. Resolve open questions before a live run.",
                classes="muted",
            )
            yield TextArea(
                self.recipe.model_dump_json(indent=2),
                language=JSON_LANGUAGE,
                id="recipe-editor",
                show_line_numbers=True,
                tab_behavior="indent",
            )
            yield Static("", id="recipe-error", classes="error-line")
            with Horizontal(classes="dialog-actions"):
                yield Button("Cancel", id="recipe-cancel")
                yield Button("Save recipe", id="recipe-save", variant="primary")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        try:
            recipe = Recipe.model_validate_json(self.query_one("#recipe-editor", TextArea).text)
        except Exception as exc:
            self.query_one("#recipe-error", Static).update(
                Text(str(exc).splitlines()[0], style=RED)
            )
            return
        self.dismiss(recipe)

    @on(Button.Pressed, "#recipe-save")
    def save_button(self) -> None:
        self.action_save()

    @on(Button.Pressed, "#recipe-cancel")
    def cancel_button(self) -> None:
        self.action_cancel()


class ModelBrowser(ModalScreen[str | None]):
    BINDINGS = [("escape", "cancel", "Close")]

    def __init__(self, current: str = DEFAULT_MODEL) -> None:
        super().__init__()
        self.current = current
        self.models: list[dict[str, Any]] = [
            {"id": current, "name": current, "architecture": {}, "pricing": {}}
        ]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog model-dialog"):
            yield Label("Choose the right instrument", classes="dialog-title")
            with Horizontal(classes="catalog-toolbar"):
                yield Input(placeholder="Search model or provider…", id="model-search")
                yield Button("Refresh catalog", id="models-refresh")
            yield Static(
                "Refresh retrieves public catalog metadata. It does not run a model.",
                id="catalog-status",
                classes="muted",
            )
            yield DataTable(id="model-table", cursor_type="row", zebra_stripes=False)
            yield Static("", id="model-info", classes="muted")
            with Horizontal(classes="dialog-actions"):
                yield Button("Cancel", id="models-cancel")
                yield Button("Use selected model", id="models-select", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#model-table", DataTable).add_columns(
            "Model", "Output", "Input / 1M", "Output / 1M"
        )
        self.populate()

    def populate(self, query: str = "") -> None:
        table = self.query_one("#model-table", DataTable)
        table.clear()
        for model in self.models:
            model_id = model.get("id", "")
            if query.casefold() not in (model_id + " " + model.get("name", "")).casefold():
                continue
            pricing = model.get("pricing") or {}

            def price(key: str) -> str:
                try:
                    return f"${float(pricing[key]) * 1_000_000:g}"
                except (KeyError, TypeError, ValueError):
                    return "—"

            modalities = (
                ",".join((model.get("architecture") or {}).get("output_modalities", [])) or "—"
            )
            table.add_row(model_id, modalities, price("prompt"), price("completion"), key=model_id)

    @on(Input.Changed, "#model-search")
    def search(self, event: Input.Changed) -> None:
        self.populate(event.value)

    @on(Button.Pressed, "#models-refresh")
    def refresh(self) -> None:
        self.fetch_catalog()

    @work(exclusive=True)
    async def fetch_catalog(self) -> None:
        button = self.query_one("#models-refresh", Button)
        button.disabled = True
        status = self.query_one("#catalog-status", Static)
        status.update("Reading the OpenRouter catalog…")
        try:
            from airoute.openrouter import OpenRouterClient

            async with OpenRouterClient() as client:
                self.models = await client.list_models(refresh=True)
            self.populate(self.query_one("#model-search", Input).value)
            status.update(
                Text(
                    f"{len(self.models):,} models · published prices · endpoint capability checks happen before execution",
                    style=MUTED,
                )
            )
        except Exception as exc:
            status.update(Text(f"Catalog unavailable: {exc}", style=RED))
        finally:
            button.disabled = False

    @on(DataTable.RowHighlighted, "#model-table")
    def highlight(self, event: DataTable.RowHighlighted) -> None:
        model = next((m for m in self.models if m.get("id") == event.row_key.value), None)
        if model:
            supported = model.get("supported_parameters") or []
            text = f"Context: {model.get('context_length', '—')} · settings: {', '.join(supported) if isinstance(supported, list) else ', '.join(supported.keys())}"
            self.query_one("#model-info", Static).update(Text(text, style=MUTED))

    def choose(self) -> None:
        table = self.query_one("#model-table", DataTable)
        if table.row_count:
            self.dismiss(str(table.get_row_at(table.cursor_row)[0]))

    @on(DataTable.RowSelected, "#model-table")
    def select_row(self) -> None:
        self.choose()

    @on(Button.Pressed, "#models-select")
    def select_button(self) -> None:
        self.choose()

    @on(Button.Pressed, "#models-cancel")
    def cancel_button(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class RunConfig(ModalScreen[RunOptions | None]):
    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, recipe: Recipe) -> None:
        super().__init__()
        self.recipe = recipe

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog config-dialog"):
            yield Label("Make the comparison count", classes="dialog-title")
            yield Static(
                f"{len(self.recipe.steps)} {'step' if len(self.recipe.steps) == 1 else 'steps'} · {len(self.recipe.cases)} cases · review the recipe before live execution",
                classes="muted",
            )
            with VerticalScroll(classes="config-fields"):
                yield Label("Candidate model", classes="field-label")
                with Horizontal(classes="model-field"):
                    yield Input(self.recipe.default_model, id="run-model")
                    yield Button("Browse", id="run-browse")
                with Horizontal(classes="field-row"):
                    with Vertical():
                        yield Label("Budget · USD", classes="field-label")
                        yield Input("1.00", id="run-budget", type="number")
                    with Vertical():
                        yield Label("Output token limit", classes="field-label")
                        yield Input("512", id="run-tokens", type="integer")
                    with Vertical():
                        yield Label("Repeats", classes="field-label")
                        yield Input("1", id="run-repeats", type="integer")
                with Horizontal(classes="field-row"):
                    with Vertical():
                        yield Label("Reasoning effort", classes="field-label")
                        yield Select(
                            [
                                (label, value)
                                for label, value in [
                                    ("Provider default", "default"),
                                    ("None", "none"),
                                    ("Minimal", "minimal"),
                                    ("Low", "low"),
                                    ("Medium", "medium"),
                                    ("High", "high"),
                                    ("Extra high", "xhigh"),
                                ]
                            ],
                            value="default",
                            allow_blank=False,
                            id="run-reasoning",
                        )
                    with Vertical():
                        yield Label("Pin provider · optional", classes="field-label")
                        yield Input(placeholder="Provider slug", id="run-provider")
                yield Checkbox(
                    "Compare against the model in the recipe", id="run-compare", value=True
                )
                if self.recipe.unresolved:
                    yield Static(
                        Text(
                            f"{len(self.recipe.unresolved)} unresolved recipe item(s). A local preview explains the gaps.",
                            style=COPPER,
                        )
                    )
                if not os.environ.get("OPENROUTER_API_KEY"):
                    yield Static(
                        "Set OPENROUTER_API_KEY in your shell to enable live testing.",
                        classes="muted",
                    )
                yield Static(
                    "A local preview makes no model requests. Live testing sends recipe inputs to OpenRouter.",
                    classes="muted",
                )
            yield Static("", id="run-validation", classes="error-line")
            with Horizontal(classes="dialog-actions"):
                yield Button("Cancel", id="run-cancel")
                yield Button("Preview locally", id="run-preview", variant="primary")
                yield Button(
                    "Run live · paid",
                    id="run-live",
                    variant="warning",
                    disabled=not bool(os.environ.get("OPENROUTER_API_KEY")),
                )

    @on(Button.Pressed, "#run-browse")
    def browse(self) -> None:
        self.app.push_screen(
            ModelBrowser(self.query_one("#run-model", Input).value or DEFAULT_MODEL),
            self.apply_model,
        )

    def apply_model(self, model: str | None) -> None:
        if model:
            self.query_one("#run-model", Input).value = model

    def submit(self, *, live: bool) -> None:
        try:
            effort = self.query_one("#run-reasoning", Select).value
            options = RunOptions(
                model=self.query_one("#run-model", Input).value.strip() or None,
                budget_usd=float(self.query_one("#run-budget", Input).value),
                max_output_tokens=int(self.query_one("#run-tokens", Input).value),
                repeats=int(self.query_one("#run-repeats", Input).value),
                provider=self.query_one("#run-provider", Input).value.strip() or None,
                reasoning_effort=None if effort == "default" else str(effort),
                compare_current=self.query_one("#run-compare", Checkbox).value,
                dry_run=not live,
            )
            if live and not os.environ.get("OPENROUTER_API_KEY"):
                raise ValueError("OPENROUTER_API_KEY is not set.")
        except Exception as exc:
            self.query_one("#run-validation", Static).update(
                Text(str(exc).splitlines()[0], style=RED)
            )
            return
        self.dismiss(options)

    @on(Button.Pressed, "#run-preview")
    def preview(self) -> None:
        self.submit(live=False)

    @on(Button.Pressed, "#run-live")
    def live(self) -> None:
        self.submit(live=True)

    @on(Button.Pressed, "#run-cancel")
    def cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class RunResults(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss", "Back")]

    def __init__(self, run: RunRecord) -> None:
        super().__init__()
        self.run = run

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog results-dialog"):
            yield Label(
                "Measured, not imagined"
                if not self.run.options.dry_run
                else "Your experiment, before execution",
                classes="dialog-title",
            )
            yield Static(
                Text(f"{self.run.recipe_name} · {self.run.status} · {self.run.id}", style=MUTED)
            )
            with TabbedContent(id="results-tabs"):
                with TabPane("Summary", id="result-summary"):
                    with VerticalScroll():
                        yield Static(metric_table(self.run), id="result-metrics")
                        yield Static("—  unavailable / not measured", classes="muted")
                        yield Static(
                            Group(
                                *(
                                    Text("• " + warning, style=COPPER)
                                    for warning in self.run.warnings
                                )
                            ),
                            id="result-warnings",
                        )
                if self.run.options.compare_current:
                    with TabPane("Compare", id="result-compare"):
                        with VerticalScroll():
                            yield Static(comparison_table(self.run), id="comparison-metrics")
                with TabPane("Requests", id="result-requests"):
                    yield DataTable(id="requests-table", cursor_type="row")
                    yield TextArea(
                        "Select a request to inspect its measurements.",
                        id="request-detail",
                        read_only=True,
                        show_line_numbers=False,
                    )
                with TabPane("Record", id="result-record"):
                    yield TextArea(
                        self.run.model_dump_json(indent=2),
                        language=JSON_LANGUAGE,
                        read_only=True,
                        show_line_numbers=True,
                    )
            yield Button("Back to the routes", id="result-close", variant="primary")

    def on_mount(self) -> None:
        table = self.query_one("#requests-table", DataTable)
        table.add_columns("Step", "Variant", "Status", "Input", "Output", "Cache read", "USD", "ms")
        for index, metric in enumerate(self.run.requests):
            table.add_row(
                metric.step_id,
                metric.variant,
                metric.status,
                number(metric.input_tokens),
                number(metric.output_tokens),
                number(metric.cache_read_tokens),
                money(metric.cost_usd),
                number(metric.latency_ms),
                key=str(index),
            )

    @on(DataTable.RowHighlighted, "#requests-table")
    def highlight(self, event: DataTable.RowHighlighted) -> None:
        index = int(str(event.row_key.value))
        self.query_one("#request-detail", TextArea).load_text(
            self.run.requests[index].model_dump_json(indent=2)
        )

    @on(Button.Pressed, "#result-close")
    def close_result(self) -> None:
        self.dismiss(None)


class RunProgress(ModalScreen[RunRecord | None]):
    BINDINGS = [
        Binding("escape", "keep_progress", "Keep running", show=False, priority=True),
        Binding("q,ctrl+q,ctrl+c", "keep_progress", "Keep running", show=False, priority=True),
    ]

    def __init__(self, recipe: Recipe, options: RunOptions) -> None:
        super().__init__()
        self.recipe = recipe
        self.options = options
        self.metrics: list[RequestMetric] = []
        self.worker_handle: Any = None
        self.started = time.monotonic()
        self.finished = False
        self.stop_requested = False
        self.in_flight = False
        self.record_id = "tui-" + uuid.uuid4().hex[:12]
        self.recipe_snapshot = recipe.model_copy(deep=True)

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog progress-dialog"):
            yield Label("Following the experiment", classes="dialog-title")
            yield Static(
                "LOCAL PREVIEW"
                if self.options.dry_run
                else f"LIVE · budget ${self.options.budget_usd:.2f}",
                id="progress-status",
                classes="muted",
            )
            yield RichLog(id="run-log", highlight=False, markup=False, wrap=True)
            yield Button("Stop", id="run-stop")

    def on_mount(self) -> None:
        try:
            self.persist_progress()
        except Exception as exc:
            result = RunRecord(
                id=self.record_id,
                recipe_name=self.recipe.name,
                route_id=self.recipe.route_id,
                options=self.options,
                recipe_snapshot=self.recipe_snapshot,
                status="blocked",
                warnings=["Could not create an experiment ledger before execution: " + str(exc)],
            )
            self.dismiss(result)
            return
        self.worker_handle = self.execute()

    def persist_progress(self) -> None:
        record = RunRecord(
            id=self.record_id,
            recipe_name=self.recipe.name,
            route_id=self.recipe.route_id,
            options=self.options,
            recipe_snapshot=self.recipe_snapshot,
            requests=list(self.metrics),
            status="stopping" if self.stop_requested else "running",
            summary={
                "requests": len(self.metrics),
                "known_cost_usd": sum(
                    metric.cost_usd for metric in self.metrics if metric.cost_usd is not None
                ),
                "total_cost_usd": None,
                "in_flight": self.in_flight,
            },
            warnings=[
                "Incomplete experiment ledger. In-flight billing may be unconfirmed; this is not a final cost total."
            ],
        )
        self.app.store.save_run(record)

    def action_keep_progress(self) -> None:
        self.notify(
            "Use Stop to finish the current request and save its measurements before leaving.",
            severity="warning",
        )

    def record_event(self, event: dict[str, Any]) -> None:
        if not self.is_mounted:
            return
        log = self.query_one("#run-log", RichLog)
        kind = event.get("type", "status")
        if kind == "request_start":
            self.in_flight = True
        elif kind == "request_end":
            self.in_flight = False
        if kind == "request_end" and event.get("metric"):
            try:
                metric = RequestMetric.model_validate(event["metric"])
                self.metrics.append(metric)
                log.write(
                    Text(
                        f"{metric.step_id} · {metric.variant} · {metric.status} · {money(metric.cost_usd)}",
                        style=MINT if metric.status in {"ok", "dry_run"} else COPPER,
                    )
                )
            except Exception:
                log.write(Text(str(event.get("message", "Request finished")), style=MUTED))
        else:
            label = event.get("message") or f"{kind.replace('_', ' ')} · {event.get('step_id', '')}"
            log.write(Text(str(label), style=MUTED))
        try:
            self.persist_progress()
        except Exception as exc:
            self.stop_requested = True
            log.write(
                Text("Ledger save failed; stopping before another request: " + str(exc), style=RED)
            )

    @work(exclusive=True)
    async def execute(self) -> None:
        from airoute.runner import run_recipe

        try:
            result = await run_recipe(
                self.recipe,
                self.options,
                on_event=self.record_event,
                should_stop=lambda: self.stop_requested,
            )
        except asyncio.CancelledError:
            result = RunRecord(
                id=self.record_id,
                recipe_name=self.recipe.name,
                route_id=self.recipe.route_id,
                options=self.options,
                recipe_snapshot=self.recipe_snapshot,
                requests=self.metrics,
                status="cancelled",
                warnings=[
                    "Stopped locally. An in-flight request may already be charged; check OpenRouter usage before treating this record as a final bill."
                ],
            )
        except Exception as exc:
            result = RunRecord(
                id=self.record_id,
                recipe_name=self.recipe.name,
                route_id=self.recipe.route_id,
                options=self.options,
                recipe_snapshot=self.recipe_snapshot,
                requests=self.metrics,
                status="error",
                warnings=[str(exc)],
            )
        result.id = self.record_id
        result.recipe_snapshot = self.recipe_snapshot
        self.finished = True
        self.dismiss(result)

    @on(Button.Pressed, "#run-stop")
    def stop_run(self) -> None:
        if self.finished:
            return
        if self.stop_requested:
            if self.worker_handle:
                self.worker_handle.cancel()
            return
        self.stop_requested = True
        self.query_one("#progress-status", Static).update(
            "Finishing the current request before stopping. Immediate cancellation may leave its charge unconfirmed."
        )
        self.query_one("#run-stop", Button).label = "Cancel immediately"
        try:
            self.persist_progress()
        except Exception as exc:
            self.query_one("#run-log", RichLog).write(Text(str(exc), style=RED))


class HistoryScreen(ModalScreen[RunRecord | None]):
    BINDINGS = [("escape", "cancel", "Close")]

    def __init__(self, runs: list[RunRecord]) -> None:
        super().__init__()
        self.runs = runs

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog history-dialog"):
            yield Label("The experiment ledger", classes="dialog-title")
            yield Static(
                "Saved previews and live measurements. Select one to inspect the evidence.",
                classes="muted",
            )
            yield DataTable(id="history-table", cursor_type="row")
            yield Button("Close", id="history-close")

    def on_mount(self) -> None:
        table = self.query_one("#history-table", DataTable)
        table.add_columns("When", "Route", "Mode", "Status", "Billed USD")
        for index, run in enumerate(self.runs):
            table.add_row(
                run.started_at[:19].replace("T", " "),
                run.recipe_name,
                "preview" if run.options.dry_run else "live",
                run.status,
                money(run.summary.get("total_cost_usd")),
                key=str(index),
            )
        if not self.runs:
            self.query_one("Static").update("No saved experiments yet. Select a route and press t.")

    @on(DataTable.RowSelected, "#history-table")
    def choose(self, event: DataTable.RowSelected) -> None:
        self.dismiss(self.runs[int(str(event.row_key.value))])

    @on(Button.Pressed, "#history-close")
    def close_history(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class AirouteApp(App[None]):
    """Interactive route audit workbench. Network inference is opt-in."""

    TITLE = "airoute"
    SUB_TITLE = "follow the cost of intelligence"
    CSS_PATH = "assets/airoute.tcss"
    ENABLE_COMMAND_PALETTE = True
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("slash", "search", "Search"),
        Binding("p", "recipe", "Plan"),
        Binding("t", "test", "Test"),
        Binding("e", "export", "Export"),
        Binding("r", "rescan", "Rescan"),
        Binding("question_mark", "help", "Help"),
        Binding("m", "models", "Models", show=False),
        Binding("h", "history", "History", show=False),
        Binding("n", "notes", "Scan notes", show=False),
        Binding("j", "next_route", "Next", show=False),
        Binding("k", "previous_route", "Previous", show=False),
        Binding("1", "tab('overview')", "Overview", show=False),
        Binding("2", "tab('trace')", "Trace", show=False),
        Binding("3", "tab('source')", "Source", show=False),
        Binding("4", "tab('prompts')", "Prompts", show=False),
        Binding("5", "tab('findings')", "Findings", show=False),
        Binding("6", "tab('inputs')", "Inputs", show=False),
        Binding("7", "tab('gaps')", "Gaps", show=False),
    ]

    def __init__(
        self,
        project: Path | str,
        *,
        demo: bool = False,
        initial_scan: ScanResult | None = None,
        state_dir: Path | str | None = None,
    ) -> None:
        self._safe_monochrome = SafeMonochrome()
        super().__init__()
        self.project = Path(project).resolve()
        self.demo = demo
        self.scan: ScanResult | None = initial_scan
        self.selected_route: Route | None = None
        self.recipes: dict[str, Recipe] = {}
        self.filtered_routes: list[Route] = []
        self.stale_recipes_notified: set[str] = set()
        from airoute.storage import ProjectStore

        self.store = ProjectStore(self.project, state_dir)
        if initial_scan is not None and Path(initial_scan.project_root).resolve() != self.project:
            raise ValueError("Initial scan belongs to a different project root.")
        self.theme = "textual-dark"

    def get_line_filters(self) -> Sequence[LineFilter]:
        return [
            self._safe_monochrome if isinstance(line_filter, Monochrome) else line_filter
            for line_filter in super().get_line_filters()
        ]

    def compose(self) -> ComposeResult:
        with Horizontal(id="masthead"):
            with Vertical(id="identity"):
                yield Static(
                    "[bold #a7d8bb]airoute[/] [#687f80] / [/][#e7e4d9]code → evidence[/]",
                    id="wordmark",
                )
                yield Static("follow the cost of intelligence", id="tagline")
            yield Static(
                Text(("DEMO  ·  " if self.demo else "") + self.project.name, style=PAPER),
                id="project-label",
            )
        yield Static("Reading the codebase…", id="scan-summary")
        with Horizontal(id="workbench"):
            with Vertical(id="route-nav"):
                yield Label("ROUTES", id="routes-title")
                yield Input(placeholder="Find a route…", id="route-search")
                yield Select(
                    [
                        ("All scopes", "all"),
                        ("Production", "production"),
                        ("Tests", "test"),
                        ("Development", "development"),
                    ],
                    value="all",
                    allow_blank=False,
                    id="route-scope",
                )
                yield DataTable(
                    id="route-table",
                    cursor_type="row",
                    zebra_stripes=False,
                    show_header=True,
                    cell_padding=0,
                )
                yield Static("[/] search   [↑↓] explore", id="route-hint", markup=False)
            with Vertical(id="inspector"):
                yield Static("Choose a route to follow.", id="route-heading")
                with TabbedContent(id="inspector-tabs"):
                    with TabPane("Overview", id="overview"):
                        with VerticalScroll():
                            yield Static("Discovering AI calls…", id="overview-content")
                    with TabPane("Trace", id="trace"):
                        with VerticalScroll():
                            yield Static("", id="trace-content")
                    with TabPane("Source", id="source"):
                        yield Select(
                            [("Route entrypoint", "entry")],
                            allow_blank=False,
                            value="entry",
                            id="source-selector",
                        )
                        with VerticalScroll():
                            yield Static("", id="source-content")
                    with TabPane("Prompts", id="prompts"):
                        yield Select(
                            [("Selected route construction + payload", "route"),
                             ("Source catalog (selected scope)", "catalog")],
                            value="route", allow_blank=False, id="prompt-view",
                        )
                        yield TextArea(
                            "", id="prompt-content", read_only=True, show_line_numbers=False
                        )
                    with TabPane("Findings", id="findings"):
                        with VerticalScroll():
                            yield Static("", id="findings-content")
                    with TabPane("Inputs", id="inputs"):
                        yield Select(
                            [("Choose a call", "none")],
                            value="none",
                            allow_blank=False,
                            id="input-call",
                        )
                        yield TextArea(
                            "", id="inputs-content", read_only=True, show_line_numbers=False
                        )
                    with TabPane("Gaps", id="gaps"):
                        yield TextArea(
                            "", id="gaps-content", read_only=True, show_line_numbers=False
                        )
        yield Static("LOCAL  ·  application stays stopped", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#route-table", DataTable)
        table.add_column(
            "Route",
            width=14 if self.size.width < 100 else min(23, int(self.size.width * 0.31) - 12),
            key="route",
        )
        table.add_column("Issues", width=6, key="issues")
        if self.scan is not None:
            self.apply_scan(self.scan)
        else:
            self.scan_code()
        table.focus()

    def active_progress(self) -> RunProgress | None:
        return next(
            (
                screen
                for screen in self.screen_stack
                if isinstance(screen, RunProgress) and not screen.finished
            ),
            None,
        )

    async def action_quit(self) -> None:
        progress = self.active_progress()
        if progress:
            progress.action_keep_progress()
            return
        await super().action_quit()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if self.active_progress() and action in {
            "recipe",
            "test",
            "models",
            "history",
            "rescan",
            "export",
            "search",
            "next_route",
            "previous_route",
            "tab",
        }:
            return False
        return True

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        progress = self.active_progress()
        if progress:
            yield SystemCommand(
                "Stop the experiment",
                "Finish the current request and save its measurements",
                progress.stop_run,
            )
            return
        for command in super().get_system_commands(screen):
            if command.title != "Theme":
                yield command
        yield SystemCommand(
            "Build a route recipe", "Edit synthetic inputs and quality checks", self.action_recipe
        )
        yield SystemCommand(
            "Configure model tests", "Local preview or explicitly run live", self.action_test
        )
        yield SystemCommand(
            "Browse OpenRouter models", "Inspect the model catalog", self.action_models
        )
        yield SystemCommand(
            "Open experiment history",
            "Inspect saved previews and measurements",
            self.action_history,
        )
        yield SystemCommand(
            "Export an evidence report", "Save the current audit as HTML", self.action_export
        )
        yield SystemCommand(
            "Rescan the codebase", "Analyze changed source files", self.action_rescan
        )
        yield SystemCommand(
            "Inspect scan coverage", "Read parser warnings and coverage details", self.action_notes
        )

    @work(thread=True, exclusive=True, group="scan")
    def scan_code(self) -> None:
        try:
            from airoute.scanner import scan_project

            result = scan_project(
                self.project,
                state_dir=self.store.path if self.store.external else None,
                on_progress=lambda message: self.call_from_thread(self.set_status, message),
            )
            self.store.save_scan(result)
            self.call_from_thread(self.apply_scan, result)
        except Exception as exc:
            self.call_from_thread(self.show_scan_error, str(exc))

    def show_scan_error(self, error: str) -> None:
        self.query_one("#scan-summary", Static).update(Text("Scan could not finish", style=RED))
        self.query_one("#overview-content", Static).update(Text(error, style=PAPER))
        self.set_status("Check the project path, then press r to try again.")

    def apply_scan(self, scan: ScanResult) -> None:
        self.scan = scan
        self.query_one("#route-scope", Select).value = (
            "production" if any(route.scope == "production" for route in scan.routes) else "all"
        )
        self.populate_routes(self.query_one("#route-search", Input).value)
        message = f"LOCAL · {scan.files_scanned} files scanned · {scan.files_cached} cached · {len(scan.warnings)} scan notes [n]"
        self.set_status(message)
        if not scan.routes:
            self.show_prompts()
            self.query_one("#route-heading", Static).update("No supported AI call patterns found.")
            self.query_one("#overview-content", Static).update(
                Group(
                    Text(
                        "The scanner looks for AI requests in Python, JavaScript and TypeScript.",
                        style=PAPER,
                    ),
                    Text(
                        "Check the selected directory and the scan notes. Dynamic wrappers may need an adapter.",
                        style=MUTED,
                    ),
                    Text(""),
                    *(Text("• " + warning, style=COPPER) for warning in scan.warnings),
                )
            )

    def populate_routes(self, query: str = "") -> None:
        if self.scan is None:
            return
        selected = self.selected_route.id if self.selected_route else None
        search = query.casefold().strip()
        scope = self.query_one("#route-scope", Select).value
        scoped_routes = [
            route for route in self.scan.routes if scope == "all" or route.scope == scope
        ]
        scoped = self.scan.model_copy(update={"routes": scoped_routes})
        counts = digest(scoped)
        inventory = counts["boundaries"]
        summary = Text(
            f"{str(scope).upper()} · {len(scoped_routes)} possible routes · {counts['issues']} issues · {counts['request_controlled_calls']} request-controlled calls\n",
            style=MINT,
        )
        summary.append(
            f"All-source boundaries: {inventory.get('production', 0)} production · {inventory.get('test', 0)} test · {inventory.get('development', 0)} dev",
            style=MUTED,
        )
        self.query_one("#scan-summary", Static).update(summary)
        self.filtered_routes = [
            route
            for route in self.scan.routes
            if search
            in (
                route.name
                + " "
                + route.entrypoint.file
                + " "
                + " ".join(call.model or "" for call in route.calls)
                + " "
                + " ".join(
                    item.field
                    + " "
                    + " ".join(item.input_keys)
                    + " "
                    + " ".join(
                        str(option.value) for option in item.options if item.field == "model"
                    )
                    for call in route.calls
                    for item in call.inputs
                )
            ).casefold()
            and (scope == "all" or route.scope == scope)
        ]
        self.filtered_routes.sort(
            key=lambda route: (
                min(
                    (SEVERITY[f.severity] for f in route.findings if f.category != "gap"), default=4
                ),
                route.entrypoint.file,
                route.entrypoint.line,
            )
        )
        table = self.query_one("#route-table", DataTable)
        table.clear()
        for route in self.filtered_routes:
            severe = any(finding.severity == "high" for finding in route.findings)
            count = Text(
                "  " + str(sum(item.category != "gap" for item in grouped_findings(route))),
                style=RED if severe else COPPER if route.findings else MUTED,
            )
            table.add_row(Text(route.name, style=PAPER), count, key=route.id)
        self.query_one("#routes-title", Label).update(f"ROUTES / {len(self.filtered_routes):02}")
        if self.filtered_routes:
            index = next(
                (i for i, route in enumerate(self.filtered_routes) if route.id == selected), 0
            )
            table.move_cursor(row=index)
            self.select_route(self.filtered_routes[index])
        elif self.scan.routes:
            self.selected_route = None
            self.query_one("#route-heading", Static).update("No routes match this search.")
            self.query_one("#overview-content", Static).update(
                Text("Search by feature, source file or model name.", style=MUTED)
            )
            for content_id in ("trace-content", "source-content", "findings-content"):
                self.query_one("#" + content_id, Static).update("")
            self.show_prompts()
            self.query_one("#inputs-content", TextArea).load_text("")
            self.query_one("#gaps-content", TextArea).load_text("")

    @on(Input.Changed, "#route-search")
    def search_routes(self, event: Input.Changed) -> None:
        self.populate_routes(event.value)

    @on(Select.Changed, "#route-scope")
    def filter_scope(self, event: Select.Changed) -> None:
        self.populate_routes(self.query_one("#route-search", Input).value)
        self.show_prompts()

    @on(DataTable.RowHighlighted, "#route-table")
    def highlight_route(self, event: DataTable.RowHighlighted) -> None:
        table = self.query_one("#route-table", DataTable)
        if self.scan and table.row_count:
            current = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
            if event.row_key.value != current:
                return
            route = next((route for route in self.filtered_routes if route.id == current), None)
            if route:
                self.select_route(route)

    def select_route(self, route: Route) -> None:
        index = next(
            (i for i, item in enumerate(self.filtered_routes) if item.id == route.id), None
        )
        if index is None:
            return
        table = self.query_one("#route-table", DataTable)
        if table.cursor_row != index:
            table.move_cursor(row=index)
        if self.selected_route is route:
            return
        self.selected_route = route
        heading = Text(route.name + "\n", style=f"bold {PAPER}")
        heading.append(f"{route.entrypoint.file}:{route.entrypoint.line}", style=MUTED)
        self.query_one("#route-heading", Static).update(heading)
        self.query_one("#overview-content", Static).update(build_overview(route))
        self.query_one("#trace-content", Static).update(build_trace(route))
        source_options = [
            (
                "Route entrypoint · " + route.entrypoint.file + ":" + str(route.entrypoint.line),
                "entry",
            )
        ]
        source_options.extend(
            (call.kind + " · " + call.source.file + ":" + str(call.source.line), call.id)
            for call in route.calls
        )
        self.query_one("#source-selector", Select).set_options(source_options)
        self.show_source(route.entrypoint)
        self.show_prompts()
        self.query_one("#findings-content", Static).update(build_findings(route))
        options = [
            (f"{index}. {call.kind} · {Path(call.source.file).name}:{call.source.line}", call.id)
            for index, call in enumerate(route.calls, 1)
        ]
        self.query_one("#input-call", Select).set_options(options or [("No calls", "none")])
        self.query_one("#input-call", Select).value = route.calls[0].id if route.calls else "none"
        self.show_inputs(route.calls[0].id if route.calls else "none")

        gaps = list(
            dict.fromkeys(
                route.unresolved
                + [gap for call in route.calls for gap in call.unresolved]
                + [item.description for item in route.findings if item.category == "gap"]
            )
        )
        self.query_one("#gaps-content", TextArea).load_text(
            "ANALYSIS GAPS · possible paths, not observed traffic\n\n" + "\n\n".join(gaps)
            if gaps
            else "No recorded analysis gaps. Static analysis does not prove runtime behavior."
        )

    @on(Select.Changed, "#prompt-view")
    def change_prompt_view(self, event: Select.Changed) -> None:
        self.show_prompts()

    def show_prompts(self) -> None:
        if self.scan is None:
            return
        from airoute._prompt_components import component_text

        scope = self.query_one("#route-scope", Select).value
        components = [c for c in self.scan.prompt_components if scope == "all" or c.scope == scope]
        catalog = self.query_one("#prompt-view", Select).value == "catalog" or not self.scan.routes
        route = self.selected_route
        if not catalog and route is None:
            self.query_one("#prompt-content", TextArea).load_text("")
            return
        text = component_text(components, None if catalog else route.id if route else "")
        if not catalog and route:
            text += "\n\nRECONSTRUCTED PAYLOAD PROMPTS (separate from source components)\n"
            for call in route.calls:
                text += f"\n{call.id} · {call.model or 'unresolved model'} · {call.resolution} / {call.reachability}\n"
                for part in call.prompts:
                    text += f"[{part.role}] {len(part.template)} retained chars\n{part.template}\n"
                if not call.prompts:
                    text += json.dumps(call.request, ensure_ascii=False, indent=2) if call.request else "Request body is unresolved. Supply a fixture."
                    text += "\n"
            text += "\nUse Source catalog for declarations with unconfirmed usage."
        self.query_one("#prompt-content", TextArea).load_text(text)

    def show_inputs(self, call_id: str) -> None:
        call = (
            next((call for call in self.selected_route.calls if call.id == call_id), None)
            if self.selected_route
            else None
        )
        lines = []
        if call:
            inputs = sorted(
                call.inputs,
                key=lambda item: (
                    item.field != "model",
                    item.origin != "request",
                    item.field in {"messages", "input", "prompt", "system", "contents"},
                    item.field,
                ),
            )
            lines += [f"{call.resolution.upper()} / {call.reachability.upper()}", ""]
            lines += [item.field.upper() + " · " + input_summary(item) for item in inputs]
            lines += [
                "",
                "Possible values; explicit replay fixtures required.",
                "Request input does not establish UI visibility or validation.",
                "",
                f"SOURCE · {call.source.file}:{call.source.line}",
                "",
                "EXACT VALUES AND EVIDENCE",
                "",
            ]
            for item in inputs:
                lines += [
                    item.field.upper() + " · " + input_summary(item),
                    json.dumps(item.model_dump(mode="json"), ensure_ascii=False, indent=2),
                    "",
                ]
        self.query_one("#inputs-content", TextArea).load_text("\n".join(lines))

    @on(Select.Changed, "#input-call")
    def select_input_call(self, event: Select.Changed) -> None:
        self.show_inputs(str(event.value))

    def on_resize(self, event) -> None:
        self.set_class(event.size.width < 100, "compact")

    def show_source(self, source_ref: SourceRef) -> None:
        source, first_line = safe_source(
            self.project, source_ref.file, source_ref.line, source_ref.end_line
        )
        language = (
            "python"
            if source_ref.file.endswith(".py")
            else "typescript"
            if source_ref.file.endswith((".ts", ".tsx"))
            else "javascript"
        )
        self.query_one("#source-content", Static).update(
            Syntax(
                source,
                language,
                theme="ansi_dark",
                line_numbers=True,
                start_line=first_line,
                highlight_lines={source_ref.line},
                word_wrap=True,
                background_color=INK,
            )
        )

    @on(Select.Changed, "#source-selector")
    def select_source(self, event: Select.Changed) -> None:
        if self.selected_route is None:
            return
        call = next((call for call in self.selected_route.calls if call.id == event.value), None)
        self.show_source(call.source if call else self.selected_route.entrypoint)

    def set_status(self, message: str) -> None:
        self.query_one("#status-line", Static).update(Text(message, style=MUTED))

    def require_route(self) -> Route | None:
        if self.selected_route is None:
            self.notify("Select a route first.", severity="warning")
        return self.selected_route

    def get_recipe(self, route: Route) -> Recipe:
        if route.id not in self.recipes:
            try:
                self.recipes[route.id] = self.store.load_recipe(route.id)
            except (FileNotFoundError, ValueError, OSError):
                from airoute.planner import build_recipe

                self.recipes[route.id] = build_recipe(route, self.scan)
        recipe = self.recipes[route.id]
        if (
            self.scan
            and self.scan.fingerprint
            and recipe.code_fingerprint
            and self.scan.fingerprint != recipe.code_fingerprint
            and route.id not in self.stale_recipes_notified
        ):
            self.stale_recipes_notified.add(route.id)
            self.notify(
                "Source changed since this recipe was built. Review it before testing.",
                severity="warning",
                timeout=8,
            )
        return recipe

    def action_recipe(self) -> None:
        route = self.require_route()
        if route:
            try:
                self.push_screen(RecipeEditor(self.get_recipe(route)), self.save_recipe)
            except Exception as exc:
                self.notify(str(exc), severity="error")

    def save_recipe(self, recipe: Recipe | None) -> None:
        if recipe is not None:
            try:
                path = self.store.save_recipe(recipe)
                self.recipes[recipe.route_id] = recipe
                self.set_status(f"RECIPE SAVED · {path}")
                self.notify("Recipe saved. Press t to preview it.")
            except Exception as exc:
                self.notify(f"Could not save recipe: {exc}", severity="error")

    def action_test(self) -> None:
        route = self.require_route()
        if route:
            try:
                recipe = self.get_recipe(route)
                self.push_screen(
                    RunConfig(recipe), lambda options: self.start_test(recipe, options)
                )
            except Exception as exc:
                self.notify(str(exc), severity="error")

    def start_test(self, recipe: Recipe, options: RunOptions | None) -> None:
        if options:
            try:
                self.store.save_recipe(recipe)
            except Exception as exc:
                self.notify(f"Could not save recipe: {exc}", severity="error")
                return
            self.push_screen(RunProgress(recipe, options), self.finish_test)

    def finish_test(self, run: RunRecord | None) -> None:
        if run:
            try:
                self.store.save_run(run)
                self.set_status(f"EXPERIMENT SAVED · {run.status} · {run.id}")
            except Exception as exc:
                self.notify(f"Could not save experiment: {exc}", severity="error")
            self.push_screen(RunResults(run))

    def action_export(self) -> None:
        if self.scan is None:
            self.notify("Wait for the scan to finish.", severity="warning")
            return
        try:
            from airoute.reports import write_report

            path = self.store._directory("reports", create=True) / "audit.html"
            scope = str(self.query_one("#route-scope", Select).value)
            result = write_report(self.scan, self.store.list_runs(), path, "html", scope=scope)
            self.set_status(f"REPORT SAVED · {scope} scope · {result}")
            self.notify(f"HTML evidence report exported ({scope} scope).")
        except Exception as exc:
            self.notify(f"Export failed: {exc}", severity="error")

    def action_history(self) -> None:
        try:
            self.push_screen(
                HistoryScreen(self.store.list_runs()),
                lambda run: self.push_screen(RunResults(run)) if run else None,
            )
        except Exception as exc:
            self.notify(str(exc), severity="error")

    def action_models(self) -> None:
        self.push_screen(ModelBrowser(), self.model_selected)

    def model_selected(self, model: str | None) -> None:
        route = self.selected_route
        if model and route:
            recipe = self.get_recipe(route).model_copy(update={"default_model": model})
            self.save_recipe(recipe)

    def action_notes(self) -> None:
        if self.scan:
            self.push_screen(ScanNotes(self.scan))

    def action_rescan(self) -> None:
        self.set_status("SCANNING · following the source…")
        self.scan_code()

    def action_search(self) -> None:
        self.query_one("#route-search", Input).focus()

    def action_tab(self, name: str) -> None:
        self.query_one("#inspector-tabs", TabbedContent).active = name

    def action_next_route(self) -> None:
        table = self.query_one("#route-table", DataTable)
        table.focus()
        table.action_cursor_down()

    def action_previous_route(self) -> None:
        table = self.query_one("#route-table", DataTable)
        table.focus()
        table.action_cursor_up()

    def action_help(self) -> None:
        self.push_screen(HelpScreen())
