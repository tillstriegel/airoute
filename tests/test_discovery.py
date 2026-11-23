import json
import os
from decimal import Decimal

import httpx
import pytest
from typer.testing import CliRunner

from airoute.cli import app
from airoute.scanner import scan_project

pytestmark = pytest.mark.skipif(
    os.open not in os.supports_dir_fd
    or os.scandir not in os.supports_fd
    or not hasattr(os, "O_NOFOLLOW"),
    reason="Discovery requires no-follow directory access",
)

MODEL = "fixture/discovery-model"
KEY = "synthetic-header-only-token"
SOURCE_KEY = "sk-or-v1-" + "q" * 32
CALL = '    return text_engine.ask("answer-v3", prompt=text)'
SOURCE = f"# synthetic fixture {SOURCE_KEY}\r\ndef answer(text):\r\n{CALL}\r\n"
SAFE_SOURCE = f"# synthetic fixture [REDACTED_CREDENTIAL]\ndef answer(text):\n{CALL}\n"
CANDIDATE = {
    "file_id": "F1",
    "line": 3,
    "evidence": 'text_engine.ask("answer-v3", prompt=text)',
    "reason": "A custom wrapper receives a model selector and a prompt.",
}


def invoke(project, *args, files=("feature.py",)):
    selection = [option for file in files for option in ("--file", file)]
    return CliRunner().invoke(app, ["discover", str(project), *selection, *args])


def execute(project, *args, files=("feature.py",), budget="0.10"):
    return invoke(project, "--execute", "--model", MODEL, "--budget", budget, *args, files=files)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "feature.py").write_bytes(SOURCE.encode())
    return tmp_path


def completion(candidates, *, usage=None):
    return response_content(json.dumps({"candidates": candidates}), usage=usage)


def response_content(content, *, usage=None, finish_reason="stop", **message_fields):
    body = {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {
                    "content": content,
                    "reasoning": "HIDDEN_REASONING_MARKER",
                    **message_fields,
                },
            }
        ],
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


@pytest.fixture
def mock_router(monkeypatch):
    requests = []
    parameters = ["response_format"]
    endpoints = [
        {
            "provider_tag": "more-expensive",
            "supported_parameters": parameters,
            "pricing": {"prompt": "0", "completion": "0", "request": "0.09"},
        },
        {
            "provider_tag": "inspected",
            "supported_parameters": parameters,
            "pricing": {"prompt": "0.000001", "completion": "0.000002", "request": "0.01"},
        },
    ]
    model = {
        "id": MODEL,
        "architecture": {"output_modalities": ["text"]},
        "supported_parameters": parameters,
    }

    def inject(response):
        def handle(request):
            requests.append(request)
            assert request.url.host == "openrouter.ai"
            assert request.headers["Authorization"] == f"Bearer {KEY}"
            if request.url.path == "/api/v1/models" and request.method == "GET":
                return httpx.Response(200, json={"data": [model]})
            if request.url.path == f"/api/v1/models/{MODEL}/endpoints" and request.method == "GET":
                return httpx.Response(200, json={"data": {"endpoints": endpoints}})
            assert request.method == "POST"
            assert request.url.path == "/api/v1/chat/completions"
            return response(request) if callable(response) else response

        client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
        )
        monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
        return requests

    return inject, model, endpoints


def test_preview_is_deterministic_offline_and_displays_no_source(project, monkeypatch):
    (project / "other.ts").write_text("// µ\n", encoding="utf-8")
    (project / "unselected.js").write_text("// do not include")
    getitem = type(os.environ).__getitem__

    def no_key(environ, key):
        assert key != "OPENROUTER_API_KEY"
        return getitem(environ, key)

    def no_http(*args, **kwargs):
        pytest.fail("Preview attempted to create an HTTP client")

    monkeypatch.setattr(type(os.environ), "__getitem__", no_key)
    monkeypatch.setattr(httpx, "AsyncClient", no_http)
    first = invoke(project, "--json", files=("other.ts", "feature.py"))
    second = invoke(project, "--json", files=("feature.py", "other.ts"))
    assert first.exit_code == second.exit_code == 0, first.output
    assert first.stdout == second.stdout
    result = json.loads(first.stdout)
    assert result["status"] == "preview"
    assert result["files"] == [
        {
            "file": "feature.py",
            "line_start": 1,
            "line_end": 3,
            "source_bytes": len(SAFE_SOURCE.encode()),
        },
        {"file": "other.ts", "line_start": 1, "line_end": 1, "source_bytes": 6},
    ]
    assert not any(marker in first.stdout for marker in [SOURCE_KEY, "text_engine", "unselected"])
    assert not (project / ".airoute").exists()


def test_execution_uses_only_the_approved_snapshot_and_returns_a_hypothesis(project, mock_router):
    (project / ".env").write_text("ENVIRONMENT_MARKER")
    (project / "not-selected.ts").write_text("UNSELECTED_MARKER")
    assert scan_project(project, use_cache=False).routes == []
    inject, _, _ = mock_router
    requests = inject(completion([CANDIDATE], usage={"cost": 0.0012}))

    result = execute(project, "--json")

    assert result.exit_code == 0, result.output
    assert [request.method for request in requests] == ["GET", "GET", "POST"]
    for request in requests[:2]:
        assert request.content == b""
    body = json.loads(requests[-1].content)
    assert body["model"] == MODEL
    assert body["stream"] is False
    assert body["max_tokens"] == 1024
    assert body["response_format"] == {"type": "json_object"}
    assert body["provider"] == {
        "only": ["inspected"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    assert set(body) == {"messages", "model", "max_tokens", "stream", "response_format", "provider"}
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert json.loads(body["messages"][1]["content"]) == [{"file_id": "F1", "source": SAFE_SOURCE}]
    for marker in (KEY, SOURCE_KEY, "ENVIRONMENT_MARKER", "UNSELECTED_MARKER", str(project)):
        assert marker.encode() not in requests[-1].content
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed"
    assert payload["model"] == MODEL
    local_request = {key: value for key, value in body.items() if key not in {"provider", "model"}}
    bound = len(json.dumps(local_request, ensure_ascii=False).encode()) + 512
    assert Decimal(payload["reservation_usd"]) == (
        Decimal("0.000001") * bound + Decimal("0.000002") * 2048 + Decimal("0.01")
    )
    assert payload["provider_reported_cost_usd"] == 0.0012
    assert payload["hypotheses"] == [
        {
            "file": "feature.py",
            "line": 3,
            "status": "unverified",
            "reason": CANDIDATE["reason"],
        }
    ]
    assert all(
        marker not in result.stdout for marker in ["HIDDEN_REASONING_MARKER", CALL, SOURCE_KEY]
    )
    assert sorted(path.name for path in project.iterdir()) == [
        ".env",
        "feature.py",
        "not-selected.ts",
    ]
    assert (project / "feature.py").read_bytes() == SOURCE.encode()


def assert_refused(result, diagnostic):
    assert result.exit_code != 0, result.output
    assert result.stdout == ""
    assert diagnostic in result.stderr


def test_missing_inputs_and_invalid_budget_never_open_http(project, monkeypatch):
    def no_http(*args, **kwargs):
        pytest.fail("Unauthorized discovery attempted to create an HTTP client")

    monkeypatch.setattr(httpx, "AsyncClient", no_http)
    assert_refused(invoke(project, "--json", files=()), "--file")
    assert_refused(invoke(project, "--execute", "--budget", "1", "--json"), "--model")
    assert_refused(invoke(project, "--execute", "--model", MODEL, "--json"), "--budget")
    for invalid in ("0", "-0.01", "NaN", "Infinity", "usd", ""):
        assert_refused(execute(project, "--json", budget=invalid), "positive finite --budget")
    for invalid in ("default", "fixture/../other", "https://example.invalid/model"):
        result = invoke(project, "--execute", "--model", invalid, "--budget", "1", "--json")
        assert_refused(result, "exact OpenRouter catalog ID")
        assert invalid not in result.stderr


def test_missing_credential_never_dispatches(project, mock_router, monkeypatch):
    inject, _, _ = mock_router
    requests = inject(completion([]))
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert_refused(execute(project, "--json"), "Set OPENROUTER_API_KEY")
    assert requests == []


def test_unsafe_files_never_dispatch_and_nested_ignore_rules_apply(project, mock_router):
    outside = project.parent / "outside.py"
    outside.write_text("OUTSIDE_MARKER")
    (project / "linked.py").symlink_to(outside)
    (project / "linked-dir").symlink_to(project.parent, target_is_directory=True)
    (project / "directory.py").mkdir()
    os.mkfifo(project / "pipe.ts")
    for folder in ("node_modules", ".hidden", "config", "build", "nested", "excluded"):
        (project / folder).mkdir()
        (project / folder / "source.py").write_text("EXCLUDED_MARKER")
    (project / "nested/.gitignore").write_text("!source.py\n")
    (project / ".gitignore").write_text("nested/*.py\nignored.py\nexcluded/\n")
    for name in (
        "ignored.py",
        "credentials.ts",
        "secrets.jsx",
        ".env.local.js",
        "vite.config.ts",
        "apiKeys.py",
        "data.json",
        "notes.txt",
        "source.mjs",
        "types.d.ts",
        "bundle.min.js",
    ):
        (project / name).write_text("EXCLUDED_MARKER")

    inject, _, _ = mock_router
    requests = inject(completion([]))
    for unsafe in (
        str(outside),
        "../outside.py",
        "nested/../feature.py",
        "C:\\outside.py",
        "linked.py",
        "linked-dir/outside.py",
        "directory.py",
        "pipe.ts",
        "ignored.py",
        "IGNORED.py",
        "excluded/source.py",
        "node_modules/source.py",
        ".hidden/source.py",
        "config/source.py",
        "build/source.py",
        "credentials.ts",
        "secrets.jsx",
        ".env.local.js",
        "vite.config.ts",
        "apiKeys.py",
        "data.json",
        "notes.txt",
        "source.mjs",
        "types.d.ts",
        "bundle.min.js",
    ):
        result = execute(project, "--json", files=("feature.py", unsafe))
        assert_refused(result, "airoute · ")
        assert unsafe not in result.stderr
    alias = project.parent / "project-link"
    alias.symlink_to(project, target_is_directory=True)
    assert_refused(execute(alias, "--json"), "symlinks are refused")
    assert_refused(execute(project, "--json", files=("feature.py", "./feature.py")), "only once")
    assert_refused(execute(project, "--json", files=("feature.py",) * 9), "between 1 and 8")
    assert requests == []

    healthy = execute(project, "--json", files=("nested/source.py",))
    assert healthy.exit_code == 0, healthy.output
    assert json.loads(healthy.stdout)["hypotheses"] == []
    assert [request.method for request in requests] == ["GET", "GET", "POST"]
    assert not (project / ".airoute").exists()


def test_actual_utf8_read_and_sanitized_upload_limits(project, mock_router):
    inject, _, _ = mock_router
    requests = inject(completion([]))
    (project / "large.ts").write_text("é" * 16384, encoding="utf-8")
    (project / "bad.py").write_bytes(b"\xff")
    assert_refused(execute(project, "--json", files=("feature.py", "large.ts")), "exceeds 32 KiB")
    assert_refused(execute(project, "--json", files=("bad.py",)), "must be UTF-8")
    # The smallest known key shape grows when replaced by the redaction marker.
    (project / "grows.js").write_text("x" * 32749 + "sk-" + "x" * 16, encoding="utf-8")
    assert_refused(
        execute(project, "--json", files=("grows.js",)), "exceeds 32 KiB after sanitization"
    )
    assert requests == []
    result = execute(project, "--json", files=("large.ts",))
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["files"][0]["source_bytes"] == 32768
    sent = json.loads(requests[-1].content)["messages"][1]["content"]
    assert len(json.loads(sent)[0]["source"].encode()) == 32768


def test_javascript_source_redaction_preserves_locations_and_does_not_follow_assets(
    project,
    mock_router,
):
    github_token = "ghp_" + "g" * 20
    aws_key = "AKIA" + "A" * 16
    literal = "no-recognized-prefix-secret"
    js_call = 'return engine.complete("answer", text)'
    source = (
        f'const OPENROUTER_API_KEY = "{literal}"; // {github_token}\r\n'
        f'const credential = "{aws_key}";\u2028'
        'const local = "./context.json";\n'
        f"function f(text) {{ {js_call}; }}\n"
    )
    (project / "fixture.js").write_bytes(source.encode())
    (project / "context.json").write_text('{"secret": "ASSET_MARKER"}')
    inject, _, _ = mock_router
    requests = inject(completion([{**CANDIDATE, "file_id": "F2", "line": 4, "evidence": js_call}]))
    result = execute(project, "--json", files=("fixture.js", "feature.py"))
    assert result.exit_code == 0, result.output
    body = json.loads(requests[-1].content)
    sent = json.loads(body["messages"][1]["content"])
    assert sent[1] == {
        "file_id": "F2",
        "source": (
            'const OPENROUTER_API_KEY = "[REDACTED_CREDENTIAL]"; // [REDACTED_CREDENTIAL]\n'
            'const credential = "[REDACTED_CREDENTIAL]";\n'
            'const local = "./context.json";\n'
            f"function f(text) {{ {js_call}; }}\n"
        ),
    }
    assert "ASSET_MARKER" not in body["messages"][1]["content"]
    assert json.loads(result.stdout)["hypotheses"][0]["file"] == "fixture.js"
    assert json.loads(result.stdout)["hypotheses"][0]["line"] == 4


def test_candidate_is_validated_against_the_sent_snapshot(project, mock_router):
    inject, _, _ = mock_router

    def change_source(request):
        (project / "feature.py").write_text("# changed after selection\n")
        sent = json.loads(request.content)["messages"][1]["content"]
        assert json.loads(sent)[0]["source"] == SAFE_SOURCE
        return completion([CANDIDATE])

    inject(change_source)
    result = execute(project, "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["hypotheses"][0]["line"] == 3


def test_catalog_and_exact_decimal_budget_block_before_post(project, mock_router):
    inject, model, endpoints = mock_router
    requests = inject(completion([]))
    model["supported_parameters"] = []
    assert_refused(execute(project, "--json"), "Chat Completions route with JSON output")
    assert [request.method for request in requests] == ["GET"]
    model["supported_parameters"] = ["response_format"]
    for endpoint in endpoints:
        endpoint["supported_parameters"] = []
    assert_refused(execute(project, "--json"), "Chat Completions route with JSON output")
    assert [request.method for request in requests] == ["GET", "GET", "GET"]
    for endpoint in endpoints:
        endpoint["supported_parameters"] = ["response_format"]
    exact = "0.05000000000000000001"
    endpoints[1]["pricing"] = {"prompt": "0", "completion": "0", "request": exact}
    assert_refused(execute(project, "--json", budget="0.05"), "reservation exceeds --budget")
    assert all(request.method == "GET" for request in requests)
    result = execute(project, "--json", budget=exact)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["reservation_usd"] == exact
    assert [request.method for request in requests].count("POST") == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"file_id": "F2"},
        {"file_id": ""},
        {"file_id": "../feature.py"},
        {"file_id": []},
        {"line": 0},
        {"line": 4},
        {"line": True},
        {"line": "3"},
        {"line": 3.0},
        {"line": 2},
        {"evidence": " "},
        {"evidence": "not on this line"},
        {"reason": " \x1b "},
        {"unexpected": "extra property"},
    ],
)
def test_invalid_candidate_fails_instead_of_returning_an_empty_result(
    project, mock_router, changes
):
    inject, _, _ = mock_router
    requests = inject(completion([{**CANDIDATE, **changes}]))
    assert_refused(execute(project, "--json"), "invalid discovery response")
    assert [request.method for request in requests] == ["GET", "GET", "POST"]


@pytest.mark.parametrize(
    "response",
    [
        completion([CANDIDATE, CANDIDATE]),
        response_content("malformed PRIVATE_PROVIDER_MARKER"),
        response_content('{"candidates":[],"candidates":[]}'),
        response_content('{"candidates":[]}', finish_reason="length"),
        response_content('{"candidates":[]}', tool_calls=[{"id": "unexpected"}]),
        httpx.Response(200, text="invalid upstream body PRIVATE_PROVIDER_MARKER"),
        httpx.Response(429, json={"error": {"message": "PRIVATE_PROVIDER_MARKER"}}),
    ],
)
def test_malformed_or_failed_provider_response_stays_out_of_output(project, mock_router, response):
    inject, _, _ = mock_router
    requests = inject(response)
    result = execute(project, "--json")
    assert_refused(result, "OpenRouter")
    assert "PRIVATE_PROVIDER_MARKER" not in result.stderr
    assert "HIDDEN_REASONING_MARKER" not in result.stderr
    assert [request.method for request in requests] == ["GET", "GET", "POST"]


def test_transport_failure_is_never_retried(project, mock_router):
    inject, _, _ = mock_router

    def timeout(request):
        raise httpx.ReadTimeout("PRIVATE_PROVIDER_MARKER", request=request)

    requests = inject(timeout)
    result = execute(project, "--json")
    assert_refused(result, "charge is unconfirmed")
    assert "PRIVATE_PROVIDER_MARKER" not in result.stderr
    assert [request.method for request in requests] == ["GET", "GET", "POST"]


def test_result_display_neutralizes_control_codes_and_credential_echoes(project, mock_router):
    inject, _, _ = mock_router
    reason = f"[bold]\x1b[31m\u202ePotential call\n{SOURCE_KEY} {KEY}\ud800"
    requests = inject(completion([{**CANDIDATE, "reason": reason}], usage={"cost": True}))
    for args in ((), ("--json",)):
        result = execute(project, *args)
        assert result.exit_code == 0, result.output
        output = result.stdout
        assert all(
            marker not in output
            for marker in (
                "\x1b",
                "\u202e",
                "\\u001b",
                "\\u202e",
                SOURCE_KEY,
                KEY,
                "HIDDEN_REASONING_MARKER",
                "provider_reported_cost_usd",
                "Provider-reported cost",
            )
        )
        assert "[bold]" in output
        assert "Potential call" in output
        assert output.count("[REDACTED_CREDENTIAL]") == 2
    assert [request.method for request in requests].count("POST") == 2


def test_valid_empty_result_is_distinct_from_failure(project, mock_router):
    inject, _, _ = mock_router
    requests = inject(completion([], usage={"cost": 0}))
    result = execute(project, "--json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed"
    assert payload["hypotheses"] == []
    assert payload["provider_reported_cost_usd"] == 0
    assert [request.method for request in requests] == ["GET", "GET", "POST"]
