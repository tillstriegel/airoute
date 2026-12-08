# Historical validation: airoute 0.1.0

These results describe the original 0.1.0 build tested on 27 October 2026, not the current `main` branch. To check your checkout, run the commands under [Reproduce](#reproduce).

## Environment

- Linux, CPython 3.12.14.
- Textual 8.2.8, Rich 14.3.4, Pydantic 2.14.1, HTTPX 0.28.1.
- Tree-sitter 0.25.2, JavaScript grammar 0.25.0, TypeScript grammar 0.23.2.
- Exact dependency resolution is in `uv.lock`.

## Automated checks

The release suite covers:

- Python/TypeScript/JavaScript source parsing, imports and wrappers, prompt assets, constant changes, previous-model-output dependencies, and unresolved branches/loops.
- Incremental cache invalidation, ignore rules, symlinks and credential redaction.
- A full scan → recipe → dry run → report workflow with HTTP prohibited and a target module that would fail if executed.
- Live-mode runner paths through an injected HTTP transport: baseline/candidate comparison, supported modalities, pricing reservations, retries, missing billing, cache/reasoning totals and stream timing.
- Regression cases where malformed responses used to lose billed costs, missing output could appear acceptable, incompatible candidates could be discovered after spending, or unterminated streams appeared complete.
- Template/condition restrictions, recursive/external schema references, regex bounds and unverified acceptance.
- Atomic records, source-content escaping, and comparison conclusions that require completed quality evaluation.
- Real headless TUI navigation, recipe editing, no-network previews, reports, small-terminal layout, graceful stopping and explicit hard cancellation with an incomplete billing record.

No tests use paid inference. The target application's Python modules or JavaScript files are never imported or executed.

## Public OpenRouter checks

Read-only HTTP checks of the actual public catalog and provider metadata succeeded. On the checked snapshot the catalog contained 691 models, including the requested `deepseek/deepseek-v4.1-flash-1017` default. Its endpoint metadata supplied 35 provider entries.

A metadata-only request preflight successfully validated the default model, selected an inspected provider and calculated a conservative reservation. The prompt was **not sent**; the check invoked only catalog/provider lookups.

This verifies public discovery and preflight wiring. It does not verify real model output, account billing, production cache reuse or any provider's semantic quality. Those require an explicit live run with the user's key.

## Visual and package checks

The screenshots in `docs/screenshots/` come from the real Textual application, not a mockup. The overview, findings, experiment configuration and compact layout were inspected at 120×38 and 80×24 terminal cells. A separate 100×32 startup/navigation check verified that the application honors `NO_COLOR`, including cropped table rows with unstyled blank segments. Recreate the screenshots with `python scripts/capture_tui.py` after installing development dependencies.

The wheel includes the TUI stylesheet and demo source. The source distribution excludes local caches, virtual environments and development coordination notes. A separate installation smoke check exercises the installed wheel outside the source directory: it discovers the eight demo routes and nine AI call sites, builds a recipe, completes an offline dry run, retains the recipe snapshot, writes an HTML report, and opens and navigates the actual TUI.

## Reproduce

```bash
uv sync --extra dev --frozen
uv run pytest -q
uv run ruff check src tests scripts
uv run python -m build --no-isolation
```

Release test count and package verification results are recorded in the accompanying `release-checks.json`.
