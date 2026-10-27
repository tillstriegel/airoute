# Architecture

The pipeline shares the versioned Pydantic records in `models.py`.

1. **Discover and parse.** `scanner.py` walks allowed source files. Python AST and Tree-sitter frontends build a small serializable representation. The cache keys files by contents; the cross-file graph is rebuilt after a scan.
2. **Trace and audit.** Supported wrappers, imports, constants, arguments and output dependencies become routes. `rules.py` adds findings with source references and evidence levels.
3. **Plan.** `planner.py` builds recipes. Unsupported branches, loops and transformations remain explicit gaps. Synthetic cases are proposals.
4. **Replay data.** `runner.py` validates a dependency graph and evaluates a restricted template/condition language. Mock steps supply data; model steps use endpoint adapters. It never imports the audited app or executes shell commands or source expressions.
5. **Account and evaluate.** `openrouter.py` discovers models, validates capabilities and pricing, pins providers and handles transport. `evaluator.py` checks outputs. The ledger retains attempts, raw usage, pricing provenance and missing measurements.
6. **Present.** CLI and TUI consume the same records. `storage.py` writes atomic JSON. `reports.py` creates exports with escaped source content.

## Boundaries

The scanner is a bounded analyzer, not a Python or JavaScript runtime. Unknown dynamic behavior stays unknown. A resolved request template means its visible construction was recovered; it does not prove deployment behavior.

Each experiment uses fixed cases and records its models, parameters and price snapshots. A result is acceptable only under explicit checks. Cost per acceptable result includes failed and retried calls. A pending human check remains unverified.

Cost reservations use inspected endpoint prices and conservative input/output allowances. Reported charges are authoritative afterward. The local guard is not a remote billing guarantee. Unknown charges stop further spending.

## Extensions

Add syntax support in the language frontend, with both supported and ambiguous examples. Do not treat a fixture as evidence of universal program behavior.

For a new audit rule, specify the observation, any hypothesis and the experiment that could verify its benefit. Model-price rankings need an explicit live catalog snapshot.

For a new endpoint, specify payload, modality validation, pricing units, output extraction and available telemetry. Verify through an injected HTTP transport. Never silently route a different modality through a text-only adapter.
