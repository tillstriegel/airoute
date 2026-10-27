import json

import httpx
from typer.testing import CliRunner

from airoute.cli import app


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
