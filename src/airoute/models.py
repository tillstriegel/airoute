"""Shared, versioned contracts for scan → recipe → experiment → report.

No model here imports or executes the audited application.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field
from airoute import DEFAULT_MODEL


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceRef(Record):
    file: str
    line: int = 1
    end_line: int | None = None
    symbol: str = ""


class Finding(Record):
    id: str
    rule_id: str
    title: str
    severity: Literal["high", "medium", "low", "info"] = "medium"
    evidence: Literal["code", "estimated", "measured"] = "code"
    description: str
    recommendation: str
    source: SourceRef | None = None
    route_id: str = ""
    call_id: str = ""
    confidence: Literal["high", "medium", "low"] = "high"
    details: dict[str, Any] = Field(default_factory=dict)
    category: Literal["observation", "hypothesis", "gap"] = "observation"


class PromptPart(Record):
    role: str = "user"
    template: str
    variables: list[str] = Field(default_factory=list)
    source: SourceRef | None = None
    is_static: bool = False


class PromptOrder(Record):
    source: SourceRef
    operation: str
    unit: Literal["messages", "text_blocks", "text", "unknown"] = "unknown"
    target: str = ""
    index_expression: str = ""
    relative_position: str = ""
    sequence: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class PromptUse(Record):
    source: SourceRef
    conditions: list[str] = Field(default_factory=list)
    operation: str = "source declaration; usage unconfirmed"
    route_ids: list[str] = Field(default_factory=list)
    order: list[PromptOrder] = Field(default_factory=list)


class PromptComponent(Record):
    id: str
    kind: Literal[
        "instruction", "message", "instruction_template", "prompt_template", "context_template",
        "tool_schema", "tool_description", "parameter_description", "source_fragment", "source_order", "catalog_data",
    ]
    role: str = ""
    template: str
    source: SourceRef
    is_static: bool = False
    variables: list[str] = Field(default_factory=list)
    char_count: int = 0
    literal_char_count: int | None = None
    extraction: Literal["value", "source_scaffold"] = "value"
    scope: Literal["production", "test", "development"] = "production"
    composition: str = ""
    uses: list[PromptUse] = Field(default_factory=list)


class InputOption(Record):
    value: Any
    input_value: Any = None
    conditions: list[str] = Field(default_factory=list)


class RequestInput(Record):
    field: str
    choice_scope: Literal["unknown", "backend", "ui", "configuration", "candidates"] = "unknown"
    origin: Literal["literal", "config", "request", "derived", "unresolved"] = "unresolved"
    input_keys: list[str] = Field(default_factory=list)
    completeness: Literal["finite", "partial", "freeform", "unknown"] = "unknown"
    options: list[InputOption] = Field(default_factory=list)
    default: Any = None
    sources: list[SourceRef] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class CallSite(Record):
    id: str
    source: SourceRef
    callee: str
    kind: Literal["chat", "image", "decision", "embedding", "rerank", "other"] = "chat"
    provider: str = "unknown"
    model: str | None = None
    model_expression: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    request: dict[str, Any] = Field(default_factory=dict)
    prompts: list[PromptPart] = Field(default_factory=list)
    context_sources: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    loop_depth: int = 0
    callers: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    inputs: list[RequestInput] = Field(default_factory=list)
    resolution: Literal["reconstructed", "influence"] = "reconstructed"
    reachability: Literal["possible", "may_reach"] = "possible"


class RouteEdge(Record):
    source: str
    target: str
    label: str = "calls"
    confidence: Literal["high", "medium", "low"] = "high"
    input_keys: dict[str, list[str]] = Field(default_factory=dict)
    value_kinds: dict[str, str] = Field(default_factory=dict)


class Route(Record):
    id: str
    name: str
    entrypoint: SourceRef
    calls: list[CallSite] = Field(default_factory=list)
    edges: list[RouteEdge] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "high"
    scope: Literal["production", "test", "development"] = "production"


class ScanResult(Record):
    schema_version: int = 7
    project_root: str
    scanned_at: str = Field(default_factory=now_iso)
    files_scanned: int = 0
    files_cached: int = 0
    files_skipped: int = 0
    language_counts: dict[str, int] = Field(default_factory=dict)
    routes: list[Route] = Field(default_factory=list)
    prompt_components: list[PromptComponent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)
    fingerprint: str = ""


class Condition(Record):
    path: str
    op: Literal["equals", "not_equals", "contains", "exists", "gt", "gte", "lt", "lte"] = "equals"
    value: Any = None


class QualityCheck(Record):
    kind: Literal[
        "contains", "not_contains", "equals", "regex", "json_schema", "max_chars", "choice", "human"
    ]
    expected: Any = None
    step_id: str | None = None
    description: str = ""


class TestCase(Record):
    __test__ = False
    id: str
    name: str
    variables: dict[str, Any] = Field(default_factory=dict)
    checks: list[QualityCheck] = Field(default_factory=list)


class RecipeStep(Record):
    id: str
    kind: Literal["chat", "image", "decision", "embedding", "rerank", "mock"] = "chat"
    model: str | None = None
    endpoint: str | None = None
    request: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    when: Condition | None = None
    retries: int = Field(default=0, ge=0, le=5)
    fallback_models: list[str] = Field(default_factory=list)
    mock_response: Any = None
    source: SourceRef | None = None


class Recipe(Record):
    schema_version: int = 1
    name: str
    route_id: str
    project_root: str = ""
    created_at: str = Field(default_factory=now_iso)
    code_fingerprint: str = ""
    default_model: str = DEFAULT_MODEL
    steps: list[RecipeStep]
    cases: list[TestCase]
    assumptions: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


class RunOptions(Record):
    model: str | None = None
    compare_current: bool = False
    repeats: int = Field(default=1, ge=1, le=100)
    budget_usd: float = Field(default=1.0, gt=0, le=10000)
    max_output_tokens: int = Field(default=512, ge=1, le=131072)
    timeout_seconds: float = Field(default=60, gt=0, le=600)
    provider: str | None = None
    reasoning_effort: str | None = None
    stream: bool = True
    dry_run: bool = True


class CheckResult(Record):
    kind: str
    passed: bool | None = None
    description: str = ""
    detail: str = ""


class RequestMetric(Record):
    id: str
    case_id: str
    step_id: str
    variant: str = "candidate"
    repeat: int = 0
    attempt: int = 0
    requested_model: str
    served_model: str | None = None
    provider: str | None = None
    generation_id: str | None = None
    status: Literal["ok", "error", "skipped", "budget_blocked", "dry_run"] = "ok"
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    latency_ms: float | None = None
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    reasoning_effort: str | None = None
    effective_reasoning: Any = None
    output: Any = None
    error: str | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    raw_usage: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunRecord(Record):
    schema_version: int = 1
    id: str
    recipe_name: str
    route_id: str
    started_at: str = Field(default_factory=now_iso)
    finished_at: str | None = None
    options: RunOptions
    recipe_snapshot: Recipe | None = None
    requests: list[RequestMetric] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    status: str = "completed"
