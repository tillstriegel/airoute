# airoute

**Follow the cost of intelligence.**

A terminal workbench and scriptable CLI for auditing AI usage in Python and JavaScript/TypeScript projects. Trace each request path, inspect its context, identify likely waste, and compare isolated experiments against explicit quality checks.

The core workflow works offline. The audited application is never imported or started.

![The airoute terminal workbench](docs/tui-preview.png)

## Install

Requires Python 3.11+. From this source directory, choose one:

```bash
pipx install .       # Isolated, globally available command
uv tool install .    # Alternative using uv
```

Or use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows, activate with `.venv\Scripts\activate`. Textual supports macOS, Linux, and Windows terminals; this release was exercised on Linux with Python 3.12.

The release bundle includes a universal wheel: `pipx install dist/airoute_auditor-0.1.0-py3-none-any.whl`.

## Start here

```bash
airoute demo                 # Audit the included sample project
airoute tui /path/to/repo    # Open your own codebase
airoute                     # Open the current directory in an interactive terminal
airoute doctor              # Dependencies and credential presence
```

The demo contains intentionally inefficient source, not simulated measurements. It makes no paid requests. Files are copied to a temporary project so you can edit recipes and export reports without modifying the installation.

The left pane searches routes, models and input keys, filters source scope, and orders actionable issues first. The right pane contains Overview, Trace, Source, Prompts, Findings, Inputs [6], and Gaps [7]. Inputs shows exact possible values, mappings, defaults, conditions and source references for each request. Actions open the recipe editor, experiment configuration, model browser, history, and report export. Help and the command palette expose shortcuts. The interface works with keyboard or mouse and adapts to an 80×24 terminal.

## Scriptable workflow

```bash
airoute scan ./my-app
airoute trace summarize --path ./my-app
airoute plan summarize --path ./my-app
airoute test summarize --path ./my-app
airoute report --path ./my-app --format html
```

Use the route ID shown by `scan` when a name is ambiguous. `plan` saves JSON under `.airoute/recipes/`. `test` accepts its route ID, name, or an explicit JSON path. The default test is a **local dry run**, with no price lookup or inference calls.

`trace`, `plan`, and `report` use the saved scan when available. Run `scan` after source changes. Changed files are reparsed, and the route graph is rebuilt to propagate dependency changes.

```bash
airoute scan . --json
airoute scan . --fail-on high       # CI exit 3 for high-severity findings
airoute trace ROUTE_ID --json
airoute prompts --path ./my-app          # Source components, sizes and usage evidence
airoute prompts --path ./my-app --full   # Full source text and conditions
airoute plan ROUTE_ID --output recipe.json
airoute test recipe.json --json
airoute history --json
airoute report --format json --output audit.json
airoute report --format md --output audit.md
```

Test execution returns exit 2 for a blocked, interrupted, or incomplete run, and exit 4 if evaluated quality checks fail. Unverified quality remains explicitly unverified. Other command errors return a nonzero status. Use `airoute COMMAND --help` for options.

## What it analyzes

Python AST and Tree-sitter parsers find explicit SDK/HTTP request patterns, trace supported local wrappers and imports, resolve constants and arguments, and link earlier AI outputs to later calls. Source files are parsed, never executed.

Rules cover unstable prompt prefixes, duplicated instructions, large or growing context, model/task-fit hypotheses, excessive reasoning, missing output bounds, loop amplification, repeated full-text generation, and image size/count settings. Every finding carries a source, recommendation, confidence, and evidence type. RAG recommendations remain conditional because some tasks require the complete source.

The Prompts tab, `prompts` command, and HTML/Markdown reports also show a source component catalog. Python and JS/TS/TSX source collectors retain system/developer instructions, prompt wrappers, history insertions, tool schemas and nested descriptions. Python schemas use compact serialized JSON; JS schemas retain source syntax. Supported aliases, imported constants, helper returns, conditional alternatives, and referenced text/Markdown/JSON assets retain definition or asset sources. Small local/imported wrappers can bind literal arguments while runtime bodies remain holes. Order evidence distinguishes message order from text-block and text order, with conditional positions or the exact source index when its meaning is unknown. Zero-character `source_order` records describe assembly; referenced `catalog_data` records show a selected data projection with runtime filters/links/size unconfirmed. Each record shows retained characters, placeholders, and available construction conditions. Static means the retained source text is fixed; it does not prove runtime inclusion.

When symbolic construction loses text, a bounded source-only pass can retain f-string, concatenation and `.format` scaffolding, referenced helper fragments, conditional prefixes and tool-result guidance. These records are labelled `source_scaffold`; their known literal character count excludes inserted runtime holes. Retained template length includes the hole markers and is not a rendered payload size. Runtime skill bodies, tool results and history remain unknown. Roles are retained where message construction supplies evidence; unlinked helpers can keep an unknown role.

The catalog remains available when a route payload is unresolved. Use the Prompts view selector for the selected route or the source catalog, and `prompts --scope all` for all source scopes. `prompts --route ROUTE_ID` restricts the list to explicit construction-function paths in the route graph. These paths show source reachability, not confirmed payload membership or measured call usage. Unlinked declarations are labelled usage unconfirmed. Fragments, alternative branches and whole schemas overlap, so their sizes must not be summed as simultaneous overhead. These records never feed recipes or choose replay values. Existing reconstructed payload prompts remain separate. Character counts are not provider token counts or cost estimates.

The scanner honors `.gitignore` and excludes dependencies, build outputs, state, secret files, and symlinks. Reports disclose discovery coverage and unresolved paths. Content hashes make repeat scans incremental.

## Optional AI-assisted discovery

Use `discover` to look for potential AI calls and custom wrappers in explicitly selected source files. The default preview works offline and lists relative paths, line ranges, and sanitized UTF-8 byte counts without printing source. Review the files before opting in.

```bash
airoute discover ./my-app --file src/answer.py --file src/model-wrapper.ts

airoute discover ./my-app --file src/answer.py --file src/model-wrapper.ts \
  --execute --model openai/gpt-4.1-mini --budget 0.10 --json
```

Execution requires `OPENROUTER_API_KEY` and an exact OpenRouter catalog ID compatible with JSON output. It shares the selected sanitized source with OpenRouter and one inspected provider in a single tool-free request. The budget is a local USD reservation limit. The provider controls actual billing, and the command shows the provider-reported cost when available. Credential redaction is best-effort and does not scan for PII. Select only source you are allowed to share.

Discovery covers only the selected files, up to eight `.py`, `.js`, `.jsx`, `.ts`, or `.tsx` files and 32 KiB of UTF-8 source in total, both before and after sanitization. It rejects selections over the limit and excludes ignored, hidden, configuration, and credential paths. Use actual on-disk paths without symlinks. Discovery requires no-follow directory access on macOS or Linux.

All candidates are **unverified hypotheses** that refer to lines in the shared snapshot. Results go to stdout as text or JSON and stay out of audit state, reports, and recipes. The deterministic audit workflow remains offline.

## Live OpenRouter experiments

Set `OPENROUTER_API_KEY` in your shell or secret manager. The application reads it without writing it to recipes or reports.

```bash
airoute models --search deepseek    # Public catalog; no paid requests
airoute models --modality image

airoute test recipe.json --execute --budget 1.00

airoute test recipe.json --execute --budget 2.00 \
  --compare-current --model deepseek/deepseek-v4.1-flash-1017 \
  --repeats 3 --max-output-tokens 512
```

The default text candidate is `deepseek/deepseek-v4.1-flash-1017`. The baseline retains the recipe's source model. Non-text steps keep their explicit model unless overridden. Use exact OpenRouter catalog IDs; native provider aliases may need explicit mapping in the recipe. A global override must suit each affected step.

Adapters cover Chat Completions, Responses, images, Decisions, embeddings, and reranking. Capabilities, parameters, providers and published prices are checked. Unsupported modalities or opaque billing are reported rather than silently transformed.

Before each request, the spending guard reserves a conservative amount, caps text output, and pins an inspected provider. Reported charges are reconciled afterward. Unknown charges stop further spending. This is **local accounting, not a provider-enforced invoice ceiling**. Image tests need published pricing units that can be bounded. No prices are invented.

Live execution blocks while a recipe has unresolved application behavior. Supply explicit fixtures/steps and resolve those entries first. Clearing a gap is an assertion that you reviewed it, not an automatic repair.

## Measurements and quality

- Reported request and route cost, failed attempts, retries, and cost per acceptable result.
- Input/output/reasoning tokens and cache reads/writes, where exposed.
- Requested reasoning effort and returned effective settings, where exposed.
- Time to first visible streamed output, request latency, and visible tokens/second when timing and token breakdown permit it.
- Median latency; p95 only with at least 20 observations.
- Explicit acceptance checks, failures, and unverified quality.

Missing telemetry stays unavailable. Reasoning is a breakdown of completion usage, never an extra billed token total. Cache hits come from reported usage, not request order. Repeated requests demonstrate behavior in that setup, not production hit rates.

Recipes contain steps, fixtures, dependencies, optional conditions, retries/fallbacks and checks. Templates support `{{input.document}}` and `{{steps.extract.output}}`; they never evaluate Python or JavaScript. Mock steps supply tool/database data. Model-requested tools are never executed automatically.

The planner proposes small, typical and large inputs. These are starting fixtures, not production distributions. Its human check deliberately leaves quality unverified until you provide independent acceptance criteria. Available checks include exact values, required/forbidden text, bounded regex, JSON Schema with local references, length, allowed choices, and human review.

See [recipe authoring](docs/recipes.md) and the [known-answer title example](examples/recipes/extract-title.json). Syntax checks alone do not establish semantic quality.

## Reports and state

Self-contained HTML, Markdown and JSON reports combine prioritized findings, routes, experiments and coverage. Baseline/candidate tables compare cost per acceptable result, observed check pass rate, and latency. Runs retain an exact recipe snapshot, so later recipe edits do not overwrite the experiment's fixtures. State lives in `.airoute/`: `scan.json`, `cache.json`, `recipes/`, `runs/`, and `reports/`.

Add `.airoute/` to the audited project's ignore file if you do not want to version local records. Records may contain prompts, fixtures and model outputs. Obvious credential literals are redacted; this is not a general personal-data classifier.

Use `--state-dir` to keep all audit state outside a read-only project. Give each project its own directory. The store binds that directory to the canonical project root and rejects root mismatches and symlinked state paths.

```bash
airoute scan /path/to/app --state-dir /path/to/audit-state
airoute trace ROUTE_ID --path /path/to/app --state-dir /path/to/audit-state
airoute plan ROUTE_ID --path /path/to/app --state-dir /path/to/audit-state
airoute test ROUTE_ID --path /path/to/app --state-dir /path/to/audit-state
airoute history --path /path/to/app --state-dir /path/to/audit-state
airoute report --path /path/to/app --state-dir /path/to/audit-state
airoute report --path /path/to/app --state-dir /path/to/audit-state --scope all
airoute tui /path/to/app --state-dir /path/to/audit-state
```

For the current local source, use `uv run --project /path/to/airoute airoute ...`. `uv tool run --from /path/to/airoute` may reuse a cached wheel. No audited application needs to be installed or started.

`scan` and HTML/Markdown reports show production routes by default; `--scope all`, `--scope test`, and `--scope development` expose the other inventories. JSON always includes all scopes. Provider boundary counts use unique source locations, while route requests represent possible invocation paths. Reports share repeated input evidence, retain path contexts, and link repeated gaps to a root gap index. Analysis gaps appear separately from observations and optimization hypotheses.

The TUI exports the selected source scope and names it in the confirmation. Its overview distinguishes configurations at a shared provider site, including different model/cap settings and input origins. Finding groups identify only the call instances that produced the finding. Old source-level findings without a unique call identity remain visibly unattributed.

Request provenance distinguishes literals, imported configuration, request fields and unresolved logic. A finite mapping can constrain provider values without proving which options a UI exposes. Freeform request input stays freeform, and unknown transformations retain input evidence where supported. Possible choices never select a replay baseline. Dynamic or conditional values need explicit recipe fixtures.

Rejecting membership guards can prove accepted backend enums. Configuration mappings, backend acceptance and UI choices have separate labels. A consulted mapping can remain a partial candidate set when normalization, modality filters or overrides are unresolved. Model-specific presets do not establish a user selection control. A connected `influence / may_reach` path shows source dependence, while a reconstructed payload recovers visible request construction. Influence paths remain blocked from replay until their gaps are bound explicitly.

Scan records preserve Unicode text and combine UTF-16 surrogate pairs into Unicode characters. Unpaired surrogate code units are shown as visible `\uXXXX` text so caches, saved scans and reports remain valid UTF-8. A scan warning identifies each affected file; reconstructed values need fixture review because this representation is lossy.

If lossy escaping makes distinct object keys identical, the affected value becomes a fixture placeholder. The call and recipe remain unresolved until the collision is reviewed and the value is supplied.

## Limits of this release

- Static tracing supports specific syntax and SDK patterns. Reflection, generated code, plugin dispatch, dynamic imports and arbitrary transformations can remain unresolved.
- Explicit imports, local objects, dataclass replacement, closures, lambdas, generator calls and invoked callbacks have bounded support. Unused function references do not establish invocation. Referenced local JSON can feed finite configuration summaries through supported loops, comprehensions and dataclass records. Summaries interpret source as data; unknown effects stop the summary. They allow at most 40,000 steps, 512 items per iteration and 200 KB per JSON asset, with hash and symlink checks. Arbitrary runtime mutation and UI-to-server flows can remain unresolved.
- Configuration allocation is checked before construction and serialization: 4,096 items per container, 200,000 characters per string, four million conservative allocation units per summary and 32 million shared units per scan. These are additional limits; a JSON asset can reach the allocation limit before its size limit. Known writes or mutations invalidate stale computed/imported initializers. Unicode normalization also applies to computed values; lossy escapes or key collisions require fixture review.
- Graph tracing limits each route to 512 wrapper expansions, 20 levels and 256 requests. Symbolic expressions have a 2,048-node bound. Coverage discloses bounded routes; any otherwise omitted provider site remains as a low-confidence “boundary only” record. This is an analysis gap, not a clean route or a verified execution path.
- Production entrypoints can recover up to eight missing sink functions through separate focused influence paths. Each path keeps the same graph bounds and uses a three-level value-helper limit. Known return structure can survive that limit; effective values and runtime branch decisions remain unverified. Request inputs on trace edges help locate where field dependence becomes unknown.
- Request reconstruction does not establish production execution, traffic, cache reuse or application integration correctness.
- Synthetic tests need representative inputs and independent acceptance criteria. Human checks remain unverified; they do not auto-pass.
- Core audits and checks are deterministic. This release does not make internal LLM judging calls or automatically rewrite source code.
- Catalog membership does not imply every model can perform every task or expose every metric. Incompatible requests and unbounded pricing block explicitly.
- Dedicated audio/video generation endpoints are outside this release's adapters. Responses runs are nonstreaming, so their first-token time and generation throughput remain unavailable.
- JSON Schema checks support acyclic local references; recursive/dynamic references and schema-regex keywords are rejected with explanations.
- The shipped verification uses controlled local HTTP responses. No paid model calls were made during the build.

## Development

```bash
uv sync --extra dev --frozen
uv run pytest -q
uv run ruff check src tests
uv run python -m build --no-isolation
```

Tests cover scanner reconstruction, offline end-to-end use, transport/accounting, spending guards, quality checks, state isolation, report escaping and real headless TUI interactions. See [architecture](docs/architecture.md) and [validation](docs/validation.md).

References: [OpenRouter catalog](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties), [usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting), [prompt caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching), [images](https://openrouter.ai/docs/guides/overview/multimodal/image-generation), [Textual](https://textual.textualize.io/).

MIT license.
