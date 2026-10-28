import json

import httpx
from typer.testing import CliRunner

from airoute.cli import app


def test_external_state_workflow_keeps_audited_project_untouched(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "records"
    source = 'def ask(text): return client.chat.completions.create(model="m/test", messages=[{"role":"user", "content":text}], max_tokens=16)\n'
    (project / "app.py").write_text(source)

    async def deny_network(*args, **kwargs):
        raise AssertionError("Offline audit attempted network access")

    monkeypatch.setattr(httpx.AsyncClient, "send", deny_network)
    runner = CliRunner()
    scanned = runner.invoke(app, ["scan", str(project), "--state-dir", str(state), "--json"])
    assert scanned.exit_code == 0, scanned.output
    route = json.loads(scanned.output)["routes"][0]["id"]
    for command in [
        ["trace", route, "--json"],
        ["plan", route, "--json"],
        ["test", route, "--json"],
        ["history", "--json"],
        ["report", "--format", "html"],
    ]:
        result = runner.invoke(app, command + ["--path", str(project), "--state-dir", str(state)])
        assert result.exit_code == 0, result.output
    assert sorted(path.name for path in project.iterdir()) == ["app.py"]
    assert (project / "app.py").read_text() == source
    assert (state / "reports" / "audit.html").is_file()
    other = tmp_path / "other"
    other.mkdir()
    rejected = runner.invoke(app, ["scan", str(other), "--state-dir", str(state)])
    assert rejected.exit_code != 0
    assert "different project" in rejected.output


def test_scan_plan_preview_report_without_imports_or_network(tmp_path, monkeypatch):
    (tmp_path / "feature.py").write_text("""from openai import OpenAI
raise RuntimeError("The audited app must never execute")
client = OpenAI()

def summarize(document):
    return client.chat.completions.create(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "system", "content": "Summarize the supplied text."},
                  {"role": "user", "content": document}],
        max_tokens=64,
    )
""")

    async def deny_network(*args, **kwargs):
        raise AssertionError("Offline workflow attempted network access")

    monkeypatch.setattr(httpx.AsyncClient, "send", deny_network)
    runner = CliRunner()
    result = runner.invoke(app, ["scan", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    scanned = json.loads(result.output)
    assert scanned["routes"]
    route_id = scanned["routes"][0]["id"]
    planned = runner.invoke(app, ["plan", route_id, "--path", str(tmp_path), "--json"])
    assert planned.exit_code == 0, planned.output
    recipe = json.loads(planned.output)
    assert recipe["steps"] and recipe["cases"]
    preview = runner.invoke(app, ["test", route_id, "--path", str(tmp_path), "--json"])
    assert preview.exit_code == 0, preview.output
    record = json.loads(preview.output)
    assert record["options"]["dry_run"] is True
    assert all(row["status"] in ("dry_run", "skipped") for row in record["requests"])
    exported = runner.invoke(app, ["report", "--path", str(tmp_path)])
    assert exported.exit_code == 0, exported.output
    report = tmp_path / ".airoute" / "reports" / "audit.html"
    assert report.is_file()
    assert "Dry run" in report.read_text()


def test_live_execution_requires_explicit_budget_before_any_request(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-test-credential")
    result = CliRunner().invoke(app, ["test", "anything", "--path", str(tmp_path), "--execute"])
    assert result.exit_code == 2
    assert "explicit --budget" in result.output
    assert "synthetic-test-credential" not in result.output


def test_doctor_does_not_expose_credentials(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-test-credential")
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "configured" in result.output
    assert "synthetic-test-credential" not in result.output


def test_unicode_scan_plan_reload_and_report(tmp_path, monkeypatch):
    secret = "sk-or-v1-" + "a" * 48
    (tmp_path / "Café 😀.js").write_text(
        'throw new Error("The audited app must never execute");\n'
        "export function ask() { return client.chat.completions.create({"
        'model: "m/test", messages: [{role: "user", content: '
        r'"Café \ud83d\ude00 orphan \ud83d ' + secret + '"}], max_tokens: 10}); }',
        encoding="utf-8",
    )

    async def deny_network(*args, **kwargs):
        raise AssertionError("Offline workflow attempted network access")

    monkeypatch.setattr(httpx.AsyncClient, "send", deny_network)
    runner = CliRunner()
    for _ in range(2):
        scanned = runner.invoke(app, ["scan", str(tmp_path), "--json"])
        assert scanned.exit_code == 0, scanned.output
        scan = json.loads(scanned.output)
        call = scan["routes"][0]["calls"][0]
        assert call["prompts"][0]["template"] == (
            "Café 😀 orphan " + r"\ud83d" + " [REDACTED_CREDENTIAL]"
        )
        route_id = scan["routes"][0]["id"]
        planned = runner.invoke(app, ["plan", route_id, "--path", str(tmp_path), "--json"])
        assert planned.exit_code == 0, planned.output
        assert "Café 😀" in planned.output
        for format in ("html", "md", "json"):
            report = runner.invoke(app, ["report", "--path", str(tmp_path), "--format", format])
            assert report.exit_code == 0, report.output
    for path in (tmp_path / ".airoute").rglob("*"):
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            assert secret not in content
    html = (tmp_path / ".airoute/reports/audit.html").read_text(encoding="utf-8")
    assert "Café 😀" in html
    assert "Unpaired surrogate" in html
    markdown = (tmp_path / ".airoute/reports/audit.md").read_text(encoding="utf-8")
    assert "Café 😀" in markdown
    assert "Unpaired surrogate" in markdown
    exported = json.loads((tmp_path / ".airoute/reports/audit.json").read_text(encoding="utf-8"))
    assert exported["scan"]["routes"][0]["calls"][0]["prompts"][0]["template"] == (
        "Café 😀 orphan " + r"\ud83d" + " [REDACTED_CREDENTIAL]"
    )
