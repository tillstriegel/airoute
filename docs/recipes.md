# Recipes

`airoute plan ROUTE` creates editable JSON. The TUI validates the same schema before saving. See `examples/recipes/extract-title.json` for a complete known-answer example.

## Data bindings

Case `variables` are exposed under `input`. A whole placeholder preserves its JSON type; interpolation inside a longer string serializes objects/arrays as JSON.

```json
{"role": "user", "content": "{{input.document}}"}
```

Later steps can consume previous outputs:

```json
{
  "id": "polish",
  "kind": "chat",
  "model": "deepseek/deepseek-v4.1-flash-1017",
  "depends_on": ["draft"],
  "request": {"messages": [{"role": "user", "content": "Polish: {{steps.draft.output}}"}]}
}
```

Templates allow data paths, not functions, file reads, environment access or code.

## Mock services and conditions

```json
{"id": "lookup", "kind": "mock", "mock_response": {"body": "{{input.document}}"}}
```

Use `{{steps.lookup.output.body}}` in a later request. Tool-call continuations require explicit assistant/tool messages and mocked responses. Model-requested functions are never executed.

A step may have a `when` condition:

```json
{"path": "steps.classify.output", "op": "equals", "value": "SUMMARIZE"}
```

Operators: `equals`, `not_equals`, `contains`, `exists`, and numeric `gt`, `gte`, `lt`, `lte`. Numeric comparisons support probability thresholds from decision models. Dependencies must be acyclic. Expand loops into explicit bounded steps. Per-step limits: 0–5 retries and up to five fallback models. All attempts enter the ledger; unknown charges stop execution even if retries remain.

## Checks

Case checks apply to the final output unless `step_id` selects a specific step.

```json
[
  {"kind": "equals", "expected": "A small source of truth"},
  {"kind": "max_chars", "expected": 100}
]
```

`json_schema` expects a schema object with acyclic local references; external/recursive/dynamic references and schema-regex keywords are blocked with explanations. The separate `regex` check has bounded input length and execution time. `human` returns unverified. Include independent known answers, difficult cases and held-out representative inputs. Formatting/length checks alone do not prove semantic quality.

## Review before executing

Compare requests with source references, replace generic fixtures, supply missing mock data and branch behavior, add acceptance criteria, and update `unresolved` after addressing each gap. Preview with `airoute test recipe.json`; then add `--execute --budget 1.00` when ready.

The baseline uses each step's `model`. The candidate uses the selected override, or the default text model on chat steps. A global model override must match all affected modalities. For a mixed route, edit individual step models instead.
