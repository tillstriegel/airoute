from pathlib import Path

from airoute.scanner import scan_project


def write(root: Path, path: str, text: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def test_python_wrapper_kwargs_and_pure_prompt_builder(tmp_path):
    write(
        tmp_path,
        "app.py",
        """
MODEL = "openai/gpt-4o-mini"
def prompt(text):
    return f"Summarize: {text}"
def request(model, **options):
    return client.chat.completions.create(model=model, **options)
def summarize(document):
    return request(MODEL, messages=[{"role": "user", "content": prompt(document)}], max_tokens=100)
""",
    )
    scan = scan_project(tmp_path)
    assert len(scan.routes) == 1
    route = scan.routes[0]
    assert route.name == "summarize"
    assert route.calls[0].model == "openai/gpt-4o-mini"
    assert route.calls[0].prompts[0].template == "Summarize: {{input.document}}"
    assert route.calls[0].parameters["max_tokens"] == 100
    assert route.calls[0].source.symbol == "request"
    assert not route.unresolved


def test_dependent_calls_preserve_real_dataflow(tmp_path):
    write(
        tmp_path,
        "pipeline.py",
        """
def ask(text, model):
    response = client.chat.completions.create(model=model, messages=[{"role":"user", "content":text}], max_tokens=64)
    return response.choices[0].message.content
def write_article(document):
    brief = ask(document, "openai/gpt-4o-mini")
    return ask(brief, "openai/gpt-4o")
""",
    )
    route = scan_project(tmp_path).routes[0]
    first, second = route.calls
    assert first.id != second.id
    assert second.depends_on == [first.id]
    assert second.prompts[0].template == "{{steps." + first.id + ".output}}"
    assert not route.unresolved


def test_imported_config_changes_rebind_cached_callers(tmp_path):
    write(tmp_path, "config.py", 'MODEL = "openai/gpt-4o"\n')
    write(
        tmp_path,
        "app.py",
        """
from config import MODEL
def summarize(text):
    return client.chat.completions.create(model=MODEL, messages=[{"role":"user","content":text}], max_tokens=100)
""",
    )
    first = scan_project(tmp_path)
    assert first.routes[0].calls[0].model == "openai/gpt-4o"
    assert scan_project(tmp_path).files_cached == 2
    write(tmp_path, "config.py", 'MODEL = "openai/gpt-4o-mini"\n')
    changed = scan_project(tmp_path)
    assert changed.files_cached == 1
    assert changed.routes[0].calls[0].model == "openai/gpt-4o-mini"
    assert changed.fingerprint != first.fingerprint


def test_local_prompt_assets_are_read_and_invalidate_cache(tmp_path):
    write(tmp_path, "guide.md", "Be precise.")
    write(
        tmp_path,
        "app.py",
        """
from pathlib import Path
PROMPT = (Path(__file__).parent / "guide.md").read_text()
def summarize(text):
    return client.chat.completions.create(model="m/test", messages=[{"role":"system","content":PROMPT},{"role":"user","content":text}], max_tokens=100)
""",
    )
    first = scan_project(tmp_path)
    assert first.routes[0].calls[0].prompts[0].template == "Be precise."
    assert scan_project(tmp_path).files_cached == 1
    write(tmp_path, "guide.md", "Be accurate.")
    changed = scan_project(tmp_path)
    assert changed.files_cached == 0
    assert changed.routes[0].calls[0].prompts[0].template == "Be accurate."


def test_audit_never_executes_target_or_follows_symlinks(tmp_path):
    marker = tmp_path / "executed.txt"
    write(
        tmp_path,
        "main.py",
        f"""\nfrom pathlib import Path\nPath({str(marker)!r}).write_text("bad")\nraise RuntimeError("never import me")\ndef ask(text):\n return client.chat.completions.create(model="m/test", messages=[{{"role":"user","content":text}}], max_tokens=10)\n""",
    )
    write(tmp_path, ".gitignore", "ignored.py\n")
    write(
        tmp_path,
        "ignored.py",
        'def hidden(): return client.images.generate(model="m/image", prompt="hidden")',
    )
    outside = write(
        tmp_path,
        "node_modules/foreign.py",
        'def outside(): return client.images.generate(model="m/image", prompt="outside")',
    )
    (tmp_path / "linked.py").symlink_to(outside)
    scan = scan_project(tmp_path)
    assert not marker.exists()
    assert scan.files_scanned == 1
    assert [r.name for r in scan.routes] == ["ask"]


def test_nested_gitignore_can_reinclude_files(tmp_path):
    write(tmp_path, ".gitignore", "*.py\n")
    write(tmp_path, "src/.gitignore", "!included.py\n")
    write(
        tmp_path,
        "src/included.py",
        'def ask(): return client.images.generate(model="m/image", prompt="test")',
    )
    write(
        tmp_path,
        "src/ignored.py",
        'def ignored(): return client.images.generate(model="m/image", prompt="test")',
    )
    assert [r.name for r in scan_project(tmp_path).routes] == ["ask"]


def test_branches_and_loops_are_possible_paths_not_claimed_linear(tmp_path):
    write(
        tmp_path,
        "app.py",
        """
def route(text, choice, items):
    if choice:
        client.chat.completions.create(model="m/a", messages=[{"role":"user","content":text}])
    else:
        for item in items:
            client.chat.completions.create(model="m/b", messages=[{"role":"user","content":item}])
""",
    )
    route = scan_project(tmp_path).routes[0]
    assert len(route.calls) == 2
    assert route.calls[0].conditions == ["choice"]
    assert route.calls[1].loop_depth == 1
    assert route.unresolved
    assert route.confidence == "medium"


def test_external_context_is_explicitly_a_fixture(tmp_path):
    write(
        tmp_path,
        "app.py",
        """
def ask():
    documents = database.fetch_documents()
    return client.chat.completions.create(model="m/test", messages=[{"role":"user","content":documents}], max_tokens=100)
""",
    )
    route = scan_project(tmp_path).routes[0]
    assert any("Fixture needed" in item for item in route.unresolved)
    assert "{{input.fetch_documents_" in route.calls[0].prompts[0].template


def test_typescript_ast_wrapper_and_nested_options(tmp_path):
    write(
        tmp_path,
        "app.ts",
        """
// client.chat.completions.create({ model: "fake" });
async function ask(text: string, options: { model: string }) {
  return await client.chat.completions.create({model: options.model, messages: [{role: "user", content: `Summarize ${text}`}], max_tokens: 100});
}
export const summarize = async (document: string) => { return await ask(document, {model: "m/test"}); };
""",
    )
    scan = scan_project(tmp_path)
    route = scan.routes[0]
    assert len(scan.routes) == 1
    assert route.name == "summarize"
    assert route.calls[0].model == "m/test"
    assert route.calls[0].prompts[0].template == "Summarize {{input.document}}"
    assert not route.unresolved


def test_javascript_named_sdk_alias_and_fetch(tmp_path):
    write(
        tmp_path,
        "app.js",
        """
import { generateText as gen } from "ai";
export function summarize(text) {
 return gen({model: "m/test", messages: [{role: "user", content: text}], max_tokens: 100});
}
export async function query(text) {
 return await fetch("https://openrouter.ai/api/v1/chat/completions", {method:"POST", body: JSON.stringify({model:"m/test", messages:[{role:"user",content:text}], max_tokens:100})});
}
""",
    )
    routes = scan_project(tmp_path).routes
    assert len(routes) == 2
    assert {r.calls[0].provider for r in routes} == {"vercel-ai", "openrouter"}
    assert all(r.calls[0].model == "m/test" for r in routes)


def test_database_messages_are_not_an_anthropic_call(tmp_path):
    write(tmp_path, "app.py", 'def insert():\n return db.messages.create(data={"text":"hello"})\n')
    assert scan_project(tmp_path).routes == []


def test_secrets_are_redacted_from_results_and_cache(tmp_path):
    secret = "sk-or-v1-" + "a" * 48
    write(
        tmp_path,
        "app.py",
        f"""\ndef ask():\n return client.chat.completions.create(model="m/test", messages=[{{"role":"user","content":"Secret {secret}"}}], max_tokens=10)\n""",
    )
    scan = scan_project(tmp_path)
    assert secret not in scan.model_dump_json()
    assert secret not in (tmp_path / ".airoute/cache.json").read_text()
    assert "[REDACTED_CREDENTIAL]" in scan.model_dump_json()


def test_invalid_source_reports_coverage_gap_without_crashing(tmp_path):
    write(tmp_path, "bad.py", "def broken(:\n")
    write(
        tmp_path,
        "good.py",
        'def ask(): return client.images.generate(model="m/image", prompt="hi")',
    )
    scan = scan_project(tmp_path)
    assert scan.files_scanned == 1
    assert len(scan.routes) == 1
    assert any("bad.py" in warning for warning in scan.warnings)


def test_loop_assembled_context_is_not_silently_one_iteration(tmp_path):
    write(
        tmp_path,
        "app.py",
        """
def summarize(documents):
    messages = []
    for document in documents:
        messages.append({"role":"user", "content":document})
    return client.chat.completions.create(model="m/test", messages=messages, max_tokens=100)
""",
    )
    route = scan_project(tmp_path).routes[0]
    assert route.unresolved
    assert route.calls[0].request["messages"] == "{{input.loop_messages}}"


def test_comprehension_calls_are_discovered_and_marked_unresolved(tmp_path):
    write(
        tmp_path,
        "app.py",
        """
def batch(documents):
    return [client.chat.completions.create(model="m/test", messages=[{"role":"user","content":doc}], max_tokens=10) for doc in documents]
""",
    )
    route = scan_project(tmp_path).routes[0]
    assert route.calls[0].loop_depth == 1
    assert route.unresolved


def test_known_ai_http_boundary_with_dynamic_payload_is_discovered_without_guessing(tmp_path):
    write(
        tmp_path,
        "transport.py",
        """
BASE = "https://openrouter.ai"
class Adapter:
    async def send(self, prepared):
        await self.http.post(BASE + prepared.endpoint, json=prepared.payload)
        async with self.http.stream("POST", BASE + prepared.endpoint, json=prepared.payload):
            pass
    async def non_ai(self, payload):
        return await self.http.post("https://ordinary.example/events", json=payload)
""",
    )
    scan = scan_project(tmp_path)
    assert len(scan.routes) == 1
    route = scan.routes[0]
    assert route.name == "Adapter.send"
    assert len(route.calls) == 2
    assert {call.kind for call in route.calls} == {"other"}
    assert {call.provider for call in route.calls} == {"openrouter"}
    assert all("__dynamic_payload__" in call.request for call in route.calls)
    assert all(any("payload" in gap for gap in call.unresolved) for call in route.calls)
    assert all(any("modality" in gap for gap in call.unresolved) for call in route.calls)
    assert route.confidence == "medium"
    from airoute.planner import build_recipe

    assert build_recipe(route, scan).unresolved
