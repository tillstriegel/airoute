"""Readable reports with honest evidence labels and no executable project content."""

from __future__ import annotations

import html
import json
from airoute._prompt_order import order_text
from pathlib import Path
from typing import Any

from airoute.models import RunRecord, ScanResult
from airoute.presentation import call_groups, digest, grouped_findings, input_summary
from airoute._source import route_is_bounded, stable_id

SEVERITIES = {"high": 0, "medium": 1, "low": 2, "info": 3}


def number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"
    return str(value)


def _findings(scan: ScanResult):
    return grouped_findings(scan)


def _scoped(scan: ScanResult, scope: str) -> ScanResult:
    if scope not in {"production", "test", "development", "all"}:
        raise ValueError("Report scope must be production, test, development, or all.")
    routes = [route for route in scan.routes if scope == "all" or route.scope == scope]
    return scan.model_copy(
        update={
            "routes": routes,
            "prompt_components": [c for c in scan.prompt_components if scope == "all" or c.scope == scope],
            "coverage": {
                **scan.coverage,
                "bounded_routes": sum(route_is_bounded(route) for route in routes),
            },
        }
    )


def _gaps(route):
    return list(
        dict.fromkeys(route.unresolved + [gap for call in route.calls for gap in call.unresolved])
    )


def _md(value: Any) -> str:
    import re

    return re.sub(r"([\\`*\[\]{}()_|])", r"\\\1", html.escape(str(value))).replace("\n", " ")


def _comparison(run: RunRecord) -> tuple[list[tuple[str, str, str, str]], str | None]:
    variants = run.summary.get("variants", {})
    rows = []
    for variant in ("baseline", "candidate"):
        if variant in variants:
            stats = variants[variant]
            rate = stats.get("quality_pass_rate")
            rows.append(
                (
                    variant,
                    number(stats.get("cost_per_acceptable_result_usd"), 6),
                    "unverified" if rate is None else f"{rate:.1%}",
                    number(stats.get("median_latency_ms")),
                )
            )
    note = None
    if len(rows) == 2 and not run.options.dry_run:
        baseline, candidate = variants["baseline"], variants["candidate"]
        old_cost, new_cost = (
            baseline.get("cost_per_acceptable_result_usd"),
            candidate.get("cost_per_acceptable_result_usd"),
        )
        old_quality, new_quality = (
            baseline.get("quality_pass_rate"),
            candidate.get("quality_pass_rate"),
        )
        if run.status != "completed":
            note = "The comparison did not complete. Partial measurements are shown; no quality-preserving savings conclusion is available."
        elif old_quality is not None and new_quality is not None and new_quality < old_quality:
            note = "The candidate passed a smaller share of the evaluated cases. A lower token price alone is insufficient to recommend it."
        elif (
            old_cost
            and new_cost is not None
            and old_quality is not None
            and new_quality is not None
            and not baseline.get("quality_unverified_routes")
            and not candidate.get("quality_unverified_routes")
        ):
            difference = (1 - new_cost / old_cost) * 100
            direction = "lower" if difference >= 0 else "higher"
            note = f"The candidate's cost per acceptable result was {abs(difference):.1f}% {direction} on these fixtures, with no lower observed check pass rate. This is evidence for these cases, not a production-quality guarantee."
        else:
            note = "A quality-preserving savings claim is not available: add independent acceptance checks and complete both variants."
    return rows, note


def render_markdown(
    scan: ScanResult, runs: list[RunRecord] | None = None, *, scope: str = "production"
) -> str:
    scan = _scoped(scan, scope)
    runs = runs or []
    findings = _findings(scan)
    summary = digest(scan)
    lines = [
        "# airoute · AI efficiency report",
        "",
        f"Project: {_md(scan.project_root)}",
        f"Scanned: {_md(scan.scanned_at)}",
        f"Scope: **{scope}**. Use --scope all for every source scope. JSON preserves all calls and evidence.",
        "",
        f"Provider boundaries by source scope: **{summary['boundaries'].get('production', 0)} production / {summary['boundaries'].get('test', 0)} test / {summary['boundaries'].get('development', 0)} development**. {summary['bounded_routes']} routes reached an analysis bound. Calls and routes are possibilities, not measured traffic.",
        "",
        f"**{len(scan.routes)} routes · {len(findings)} findings · {scan.files_scanned} source files · {scan.files_cached} cached files**",
        "",
        "Evidence labels: **code** = observed structure; **estimated** = hypothesis under stated assumptions; **measured** = an executed experiment. Static analysis does not prove production traffic, cache hits, or task quality.",
        "",
        "## Prioritized findings",
        "",
    ]
    component_lines = [
        "## Source prompt components", "",
        f"{len(scan.prompt_components)} source records. Retained character counts are not token counts. "
        "Fragments, alternatives and serialized schemas overlap; do not sum them. "
        "Construction paths show source reachability, not confirmed payload membership or traffic.", "",
        "| Chars | Kind / role | Source | Construction paths |",
        "| --- | --- | --- | --- |",
    ]
    for c in scan.prompt_components:
        paths = {rid for use in c.uses for rid in use.route_ids}
        size = str(c.char_count) + (f" ({c.literal_char_count} literal)" if c.extraction == "source_scaffold" else "")
        component_lines.append(
            f"| {size} | {_md(c.kind)} / {_md(c.role or 'tool/template')} | "
            f"{_md(c.source.file)}:{c.source.line} | {len(paths) if paths else 'usage unconfirmed'} |"
        )
    for c in scan.prompt_components:
        component_lines += ["", f"### {_md(c.kind)} · {_md(c.source.file)}:{c.source.line}", "",
                            f"{c.char_count} retained chars · {'static' if c.is_static else 'placeholders'} · "
                            f"Composition: {_md(c.composition or 'may overlap other templates')}", ""]
        for use in c.uses:
            component_lines += [f"- {_md(use.source.file)}:{use.source.line} · {_md(use.operation + ('; Order: ' + order_text(use.order) if use.order else ''))} · "
                                f"Conditions: {_md(' and '.join(use.conditions) or 'not established')} · "
                                f"Routes: {_md(', '.join(use.route_ids) or 'usage unconfirmed')}"]
        if c.extraction == "source_scaffold":
            component_lines += [f"Source scaffold: {c.literal_char_count} known literal chars. Holes and retained template length are not runtime payload sizes."]
        # HTML escaping inside a pre block also protects source containing fence markers.
        component_lines += ["", "<pre>" + html.escape(c.template) + "</pre>", ""]
    lines[lines.index("## Prioritized findings"):lines.index("## Prioritized findings")] = component_lines
    if not findings:
        lines.append(
            "No supported rules produced findings. Check discovery coverage and unresolved behavior before concluding the application is efficient."
        )
    for f in findings:
        if f.category == "gap":
            continue
        ref = f"{_md(f.source.file)}:{f.source.line}" if f.source else "route-level"
        lines += [
            f"### {f.severity.upper()} · {_md(f.title)}",
            "",
            f"**{f.category} / {f.confidence} confidence** · {ref} · {_md(f.rule_id)} · {len(f.details['affected_routes'])} route contexts",
            "",
            _md(f.description),
            "",
            f"**Suggested change:** {_md(f.recommendation)}",
            "",
        ]
    lines += ["## Analysis gaps", ""]
    for finding in findings:
        if finding.category == "gap":
            lines += [
                f"- **{_md(finding.title)}**: {_md(finding.description)} ({len(finding.details['affected_routes'])} route contexts)"
            ]
    lines += ["", "## Routes", ""]
    for route in scan.routes:
        lines += [
            f'<a id="{stable_id(route.id, prefix="route")}"></a>',
            f"### {_md(route.name)} · {route.scope}",
            "",
            f"ID: {_md(route.id)} · {_md(route.entrypoint.file)}:{route.entrypoint.line} · {route.confidence} trace confidence",
            "",
        ]
        for call, contexts in call_groups(route):
            lines += [
                f"- {_md(call.id)} · {call.kind} · {_md(call.model or 'runtime model; inspect inputs')} · {_md(call.source.file)}:{call.source.line}"
            ]
            if call.conditions:
                lines += [
                    f"  Possible path conditions: {_md(json.dumps(call.conditions, ensure_ascii=False))}"
                ]
            if len(contexts) > 1:
                lines += [
                    f"  {len(contexts)} equivalent input contexts: "
                    + _md(
                        json.dumps(
                            [{"id": c.id, "conditions": c.conditions} for c in contexts],
                            ensure_ascii=False,
                        )
                    )
                ]
            if call.inputs:
                lines += [
                    "",
                    "| Request field | Origin / bounds | Default | Options / conditions | Source evidence |",
                    "| --- | --- | --- | --- | --- |",
                ]
                for item in call.inputs:
                    options = json.dumps(
                        [option.model_dump() for option in item.options], ensure_ascii=False
                    )
                    refs = ", ".join(f"{ref.file}:{ref.line}" for ref in item.sources)
                    lines.append(
                        "| "
                        + " | ".join(
                            _md(value)
                            for value in (
                                item.field,
                                input_summary(item),
                                json.dumps(item.default, ensure_ascii=False),
                                options,
                                refs + " · " + " ".join(item.evidence),
                            )
                        )
                        + " |"
                    )
                lines.append("")
        if _gaps(route):
            lines += ["", "Analysis gaps:", ""] + [
                f"- [Gap {stable_id(item, prefix='gap')}](#{stable_id(item, prefix='gap')})"
                for item in _gaps(route)
            ]
        lines.append("")
    lines += ["## Root gap index", ""]
    for gap in dict.fromkeys(gap for route in scan.routes for gap in _gaps(route)):
        identifier = stable_id(gap, prefix="gap")
        lines += [f'<a id="{identifier}"></a>', f"- **{identifier}**: {_md(gap)}"]
    lines += ["## Experiments", ""]
    if not runs:
        lines.append(
            "No experiments have been executed. There are no measured savings or quality conclusions yet."
        )
    for run in runs:
        summary = run.summary
        lines += [
            f"### {_md(run.recipe_name)} · {_md(run.id)}",
            "",
            f"Status: **{_md(run.status)}** · {'dry run; no provider requests' if run.options.dry_run else 'live execution'} · {_md(run.started_at)}",
            "",
            f"- Total billed cost: {number(summary.get('total_cost_usd'), 6)} USD",
            f"- Cost per acceptable result: {number(summary.get('cost_per_acceptable_result_usd'), 6)} USD",
            f"- Input / output / reasoning tokens: {number(summary.get('input_tokens'), 0)} / {number(summary.get('output_tokens'), 0)} / {number(summary.get('reasoning_tokens'), 0)}",
            f"- Cache read / write tokens: {number(summary.get('cache_read_tokens'), 0)} / {number(summary.get('cache_write_tokens'), 0)}",
            f"- Median / p95 request latency: {number(summary.get('median_latency_ms'))} / {number(summary.get('p95_latency_ms'))} ms",
            "",
        ]
        comparison, conclusion = _comparison(run)
        if comparison:
            lines += [
                "| Variant | USD per acceptable result | Evaluated case pass rate | Median request ms |",
                "| --- | ---: | ---: | ---: |",
            ]
            lines += ["| " + " | ".join(_md(cell) for cell in row) + " |" for row in comparison]
            lines.append("")
        if conclusion:
            lines += [conclusion, ""]
        lines += [f"- {_md(warning)}" for warning in run.warnings]
        lines.append("")
    lines += [
        "## Coverage and assumptions",
        "",
        "```json",
        json.dumps(scan.coverage, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    lines += [f"- {_md(warning)}" for warning in scan.warnings]
    lines += [
        "",
        "Generated by airoute. Models, parameters, fixtures and price snapshots are preserved in the project records. Synthetic results apply to those fixtures; they are not a production guarantee.",
        "",
    ]
    return "\n".join(lines)


def render_html(
    scan: ScanResult, runs: list[RunRecord] | None = None, *, scope: str = "production"
) -> str:
    scan = _scoped(scan, scope)
    runs = runs or []

    def esc(value):
        return html.escape(str(value), quote=True)

    findings = _findings(scan)
    summary = digest(scan)
    items = []
    gap_items = []
    for f in findings:
        ref = f"{f.source.file}:{f.source.line}" if f.source else f.route_id
        contexts = "".join(
            f'<li><a href="#{stable_id(context["id"], prefix="route")}">{esc(context["id"])}</a> · {esc(context["scope"])}<pre>{esc(json.dumps(context["call_contexts"], ensure_ascii=False))}</pre></li>'
            for context in f.details["affected_routes"]
        )
        (gap_items if f.category == "gap" else items).append(
            f'<article class="finding" data-severity="{f.severity}"><div class="meta"><span class="severity {f.severity}">{f.severity}</span><span>{f.category} · {f.confidence} confidence</span><code>{esc(ref)}</code></div><h3>{esc(f.title)}</h3><p>{esc(f.description)}</p><p class="fix"><b>Suggested change</b> {esc(f.recommendation)}</p><details><summary>{len(f.details["affected_routes"])} affected route contexts</summary><ul>{contexts}</ul></details></article>'
        )
    routes = []
    for route in scan.routes:
        groups = call_groups(route)
        calls = "".join(
            f"<tr><td>{esc(c.source.file)}:{c.source.line}</td><td>{esc(c.kind)}</td><td><code>{esc(c.model or 'unresolved model')}</code></td></tr>"
            for c, _ in groups
        )
        gaps = "".join(
            f'<li><a href="#{stable_id(gap, prefix="gap")}">{stable_id(gap, prefix="gap")}</a></li>'
            for gap in _gaps(route)
        )
        controls = []
        for call, contexts in groups:
            rows = []
            for item in call.inputs:
                options = esc(
                    json.dumps(
                        [option.model_dump() for option in item.options],
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                refs = "<br>".join(
                    esc(f"{ref.file}:{ref.line} {ref.symbol}") for ref in item.sources
                )
                rows.append(
                    f"<tr><td>{esc(item.field)}</td><td>{esc(input_summary(item))}<br>Default: {esc(json.dumps(item.default, ensure_ascii=False))}</td><td><details><summary>{len(item.options)} evidenced options · {item.completeness}</summary><pre>{options}</pre></details></td><td>{refs}<br>{esc(' '.join(item.evidence))}</td></tr>"
                )
            controls.append(
                f'<details><summary>Request inputs · {esc(call.id)} · {esc(call.source.file)}:{call.source.line} · {len(contexts)} path contexts</summary><p>{esc(call.resolution)} / {esc(call.reachability)}. Request fields do not establish UI visibility or server validation. Possible values do not select a replay baseline.</p><details><summary>Path conditions</summary><pre>{esc(json.dumps([{"id": c.id, "conditions": c.conditions} for c in contexts], ensure_ascii=False))}</pre></details><div class="table-wrap"><table><thead><tr><th>Field</th><th>Origin / default</th><th>Values / conditions</th><th>Evidence</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>'
            )
        routes.append(
            f'<details id="{stable_id(route.id, prefix="route")}"><summary>{esc(route.name)} <span>{route.scope} · {len(groups)} distinct input contexts / {len(route.calls)} possible calls · {route.confidence} confidence</span></summary><div class="table-wrap"><table><thead><tr><th>Source</th><th>Type</th><th>Model</th></tr></thead><tbody>{calls}</tbody></table></div>{"".join(controls)}<details><summary>{len(_gaps(route))} distinct analysis gaps</summary><ul>{gaps}</ul></details></details>'
        )
    gap_items.append(
        "<details><summary>Root gap index</summary><ul>"
        + "".join(
            f'<li id="{stable_id(gap, prefix="gap")}">{esc(gap)}</li>'
            for gap in dict.fromkeys(gap for route in scan.routes for gap in _gaps(route))
        )
        + "</ul></details>"
    )
    routes.insert(
        0,
        f"<p>Scope: <b>{scope}</b>. Use --scope all for every source scope. JSON preserves all calls and evidence.</p>",
    )
    experiments = []
    for run in runs:
        s = run.summary
        label = "Dry run · no model requests" if run.options.dry_run else "Live experiment"
        metrics = [
            ("Billed cost / USD", number(s.get("total_cost_usd"), 6)),
            (
                "Cost per acceptable result / USD",
                number(s.get("cost_per_acceptable_result_usd"), 6),
            ),
            ("Input tokens", number(s.get("input_tokens"), 0)),
            ("Output tokens", number(s.get("output_tokens"), 0)),
            ("Reasoning tokens", number(s.get("reasoning_tokens"), 0)),
            (
                "Cache read / write",
                number(s.get("cache_read_tokens"), 0)
                + " / "
                + number(s.get("cache_write_tokens"), 0),
            ),
            ("Median latency / ms", number(s.get("median_latency_ms"))),
            ("p95 latency / ms", number(s.get("p95_latency_ms"))),
        ]
        cells = "".join(
            f"<div><span>{esc(k)}</span><strong>{esc(v)}</strong></div>" for k, v in metrics
        )
        warnings = "".join(f"<li>{esc(w)}</li>" for w in run.warnings)
        comparison, conclusion = _comparison(run)
        comparison_html = ""
        if comparison:
            comparison_cells = "".join(
                "<tr>" + "".join("<td>" + esc(cell) + "</td>" for cell in row) + "</tr>"
                for row in comparison
            )
            comparison_html = (
                '<div class="table-wrap"><table><thead><tr><th>Variant</th><th>USD per acceptable result</th><th>Evaluated case pass rate</th><th>Median request ms</th></tr></thead><tbody>'
                + comparison_cells
                + "</tbody></table></div>"
            )
        if conclusion:
            comparison_html += '<p class="fix">' + esc(conclusion) + "</p>"
        experiments.append(
            f'<article class="experiment"><div class="meta">{label} · {esc(run.status)}</div><h3>{esc(run.recipe_name)}</h3><div class="metrics">{cells}</div>{comparison_html}<ul>{warnings}</ul></article>'
        )
    coverage = esc(json.dumps(scan.coverage, indent=2, ensure_ascii=False))
    component_rows = []
    component_details = []
    for c in scan.prompt_components:
        paths = {rid for use in c.uses for rid in use.route_ids}
        ref = f"{c.source.file}:{c.source.line}"
        size = str(c.char_count) + (f" ({c.literal_char_count} literal)" if c.extraction == "source_scaffold" else "")
        component_rows.append(
            f'<tr><td>{esc(size)}</td><td><a href="#{esc(c.id)}">{esc(c.kind)} / {esc(c.role or "tool/template")}</a></td>'
            f'<td>{esc(ref)}</td><td>{len(paths) if paths else "usage unconfirmed"}</td></tr>'
        )
        uses = "".join(
            f"<li>{esc(use.source.file)}:{use.source.line} · {esc(use.operation + ('; Order: ' + order_text(use.order) if use.order else ''))} · "
            f"Conditions: {esc(' and '.join(use.conditions) or 'not established')} · "
            f"Routes: {esc(', '.join(use.route_ids) or 'usage unconfirmed')}</li>"
            for use in c.uses
        )
        component_details.append(
            f'<details id="{esc(c.id)}"><summary>{esc(c.kind)} · {c.char_count} chars · {esc(ref)}</summary>'
            f'<p>{"static" if c.is_static else "placeholders"} · Composition: {esc(c.composition or "may overlap other templates")}</p>'
            f'<p>{esc(c.extraction)} · Known literal chars: {esc(c.literal_char_count if c.literal_char_count is not None else "not separately measured")}. Holes and retained template length are not runtime payload sizes.</p>'
            f'<ul>{uses}</ul><pre>{esc(c.template)}</pre></details>'
        )
    component_html = (
        f'<p>{len(scan.prompt_components)} source records. Retained characters, not tokens. '
        'Fragments, alternatives and serialized schemas overlap; do not sum. '
        'Construction paths do not prove payload membership or traffic.</p>'
        '<div class="table-wrap"><table><thead><tr><th>Chars</th><th>Kind / role</th><th>Source</th><th>Construction paths</th></tr></thead><tbody>'
        + "".join(component_rows) + '</tbody></table></div>' + "".join(component_details)
    )
    warnings = "".join(f"<li>{esc(w)}</li>" for w in scan.warnings)
    template = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>airoute · AI efficiency report</title>
<style>
:root{color-scheme:light dark;--bg:light-dark(#f6f5ef,#101719);--ink:light-dark(#192727,#eae9df);--muted:light-dark(#526361,#9eaeaa);--line:light-dark(#d8dfd7,#2b3839);--accent:light-dark(#206a55,#9ed9ba);--fill:light-dark(#e9eee7,#182326);--warn:light-dark(#9b541f,#e5b883)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 ui-sans-serif,system-ui,sans-serif}main{max-width:1060px;padding:54px 28px 80px;margin:auto}header{padding-bottom:32px;border-bottom:1px solid var(--line)}.brand{font:600 18px ui-monospace,monospace;letter-spacing:-.7px;color:var(--accent)}h1{font-size:clamp(30px,5vw,48px);line-height:1.15;font-weight:500;letter-spacing:-1.8px;margin:28px 0 16px}h2{font-size:23px;font-weight:500;letter-spacing:-.5px;margin:48px 0 16px}h3{font-size:18px;font-weight:550;line-height:1.4;margin:12px 0}p{max-width:86ch}code{font-size:.88em;overflow-wrap:anywhere}.sub,.meta{color:var(--muted)}.sub{overflow-wrap:anywhere}.stats{display:flex;flex-wrap:wrap;gap:16px 32px;margin-top:25px}.stats strong{display:block;font-size:25px;font-weight:500}.stats span{font-size:12px;color:var(--muted)}.meta{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px;font-size:12px}.finding{padding:24px 0;border-bottom:1px solid var(--line)}.severity{text-transform:uppercase;font-size:11px;font-weight:700;letter-spacing:1px}.high,.medium{color:var(--warn)}.fix{padding-left:16px;border-left:2px solid var(--accent)}.fix b{display:block;font-size:12px;color:var(--muted);font-weight:500}.filters{display:flex;flex-wrap:wrap;gap:8px}button{font:inherit;font-size:13px;border:1px solid var(--line);color:var(--muted);background:none;padding:7px 14px;border-radius:20px;cursor:pointer}button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}button:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:3px}details{border-bottom:1px solid var(--line);padding:18px 0}summary{cursor:pointer;font-weight:500}summary span{font-weight:400;color:var(--muted);font-size:12px;margin-left:8px}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:18px 0;font-size:13px}th,td{text-align:left;padding:10px;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:500;color:var(--muted)}.experiment{padding:24px 0;border-bottom:1px solid var(--line)}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:22px;margin:24px 0}.metrics span{display:block;font-size:12px;color:var(--muted)}.metrics strong{font-size:18px;font-weight:500;overflow-wrap:anywhere}pre{background:var(--fill);padding:20px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;border-radius:8px}footer{margin-top:48px;color:var(--muted);font-size:12px}li{margin:8px 0}[hidden]{display:none!important}@media print{.filters{display:none}details{break-inside:avoid}.finding{break-inside:avoid}body{font-size:12px}main{padding:20px}}
</style></head><body><main><header><div class="brand">airoute / evidence report</div><h1>Follow the cost<br>of intelligence.</h1><div class="sub">__PROJECT__<br>__DATE__</div><div class="stats"><div><strong>__ROUTES__</strong><span>AI routes</span></div><div><strong>__FINDINGS__</strong><span>findings</span></div><div><strong>__FILES__</strong><span>source files</span></div><div><strong>__RUNS__</strong><span>experiment records</span></div></div></header>
<p class="sub">__DIGEST__</p><h2>What to improve</h2><p class="sub">Code evidence shows structure. Estimates are hypotheses. Measurements apply to the tested fixtures. Quality is unverified until suitable checks pass.</p>
<div class="filters" role="group" aria-label="Filter findings"><button aria-pressed="true" data-filter="all">All findings</button><button aria-pressed="false" data-filter="high">High</button><button aria-pressed="false" data-filter="medium">Medium</button><button aria-pressed="false" data-filter="low">Low</button><button aria-pressed="false" data-filter="info">Info</button></div>
<section id="findings">__FINDING_ITEMS__</section><h2>Source prompt components</h2>__COMPONENTS__<h2>Analysis gaps</h2>__GAP_ITEMS__<h2>Route inventory</h2>__ROUTE_ITEMS__<h2>Experiments</h2>__EXPERIMENT_ITEMS__<h2>Coverage &amp; limits</h2><pre>__COVERAGE__</pre><ul>__WARNINGS__</ul><footer>Generated by airoute. No production savings are implied without a representative workload and verified quality. Unavailable telemetry is never silently treated as zero.</footer></main>
<script>document.querySelectorAll('[data-filter]').forEach(function(b){b.addEventListener('click',function(){document.querySelectorAll('[data-filter]').forEach(function(x){x.setAttribute('aria-pressed',String(x===b))});document.querySelectorAll('.finding').forEach(function(x){x.hidden=b.dataset.filter!=='all'&&x.dataset.severity!==b.dataset.filter})})});</script></body></html>"""
    values = {
        "PROJECT": esc(scan.project_root),
        "COMPONENTS": component_html,
        "DATE": esc(scan.scanned_at),
        "ROUTES": str(len(scan.routes)),
        "FINDINGS": str(summary["issues"]),
        "DIGEST": esc(
            f"Provider boundaries: {summary['boundaries'].get('production', 0)} production / {summary['boundaries'].get('test', 0)} test / {summary['boundaries'].get('development', 0)} development. {summary['bounded_routes']} bounded routes. Static possibilities, no production measurements."
        ),
        "GAP_ITEMS": "".join(gap_items)
        or "<p>No finding gaps. Inspect route coverage and limits too.</p>",
        "FILES": str(scan.files_scanned),
        "RUNS": str(len(runs)),
        "FINDING_ITEMS": "".join(items)
        or '<p class="sub">No findings from supported rules. Review the coverage below.</p>',
        "ROUTE_ITEMS": "".join(routes) or '<p class="sub">No supported AI calls discovered.</p>',
        "EXPERIMENT_ITEMS": "".join(experiments)
        or '<p class="sub">No experiments yet. Measured costs and quality will appear after execution.</p>',
        "COVERAGE": coverage,
        "WARNINGS": warnings,
    }
    import re

    return re.sub(r"__([A-Z_]+)__", lambda match: values[match.group(1)], template)


def write_report(
    scan: ScanResult,
    runs: list[RunRecord] | None,
    path: str | Path,
    format: str = "html",
    *,
    scope: str = "production",
) -> Path:
    target = Path(path).expanduser()
    if target.is_symlink():
        raise ValueError("Refusing to overwrite a symlink with a report.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if format == "html":
        text = render_html(scan, runs, scope=scope)
    elif format in ("md", "markdown"):
        text = render_markdown(scan, runs, scope=scope)
    elif format == "json":
        text = json.dumps(
            {
                "scan": scan.model_dump(mode="json"),
                "runs": [r.model_dump(mode="json") for r in runs or []],
            },
            indent=2,
            ensure_ascii=False,
        )
    else:
        raise ValueError(f"Unsupported report format: {format}")
    target.write_text(text, encoding="utf-8")
    return target
