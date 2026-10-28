"""Inspection components must stay separate from replay and ordinary documentation."""

import json

import httpx
import pytest
from typer.testing import CliRunner
from textual.widgets import Select, TextArea

from airoute.cli import app
from airoute.planner import build_recipe
from airoute.reports import render_html, render_markdown
from airoute.scanner import scan_project
from airoute.storage import ProjectStore
from airoute.tui import AirouteApp


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Source analysis attempted network access")

    async def deny_async(*args, **kwargs):
        raise AssertionError("Source analysis attempted async network access")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny_async)


def source(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "guide.md").write_text("Keep the response clear. <script>source</script>")
    (project / "app.py").write_text("""
from pathlib import Path
raise RuntimeError("Do not import the audited app")
SYSTEM_MESSAGE = "Follow these source-owned writing rules. Keep all claims grounded."
MODEL_CONFIG = {"special": {"system_message": "Use the special writing instructions."}}
DOC = {"description": "ordinary documentation; never a prompt"}
def unused_tool():
    return [{"type":"function", "function":{"name":"unused", "description":"Unused tool prose", "parameters":{}}}]
def helper():
    return "Return a concise source-backed answer with references."
def inject(history, enabled, runtime):
    messages = [{"role":"system", "content":SYSTEM_MESSAGE}, *history]
    if enabled:
        messages.insert(1, {"role":"developer", "content": f"Check {runtime}. Keep the facts."})
    messages.append({"role":"user", "content":Path(__file__).parent.joinpath("guide.md").read_text()})
    return messages
def run(history, enabled, runtime):
    tools = [{"type":"function", "function":{"name":"lookup", "description":"Find relevant source facts.", "parameters":{"type":"object", "properties":{"query":{"type":"string", "description":"A short query."}}}}}]
    messages = inject(history, enabled, runtime)
    return client.chat.completions.create(model="m/example", messages=messages, tools=tools)
def selector(runtime):
    return client.chat.completions.create(model="m/example", messages=[{"role":"system", "content": helper()}, {"role":"user", "content":runtime}])
""")
    return project


def test_source_fragments_sizes_conditions_and_unused_tool(tmp_path):
    project = source(tmp_path)
    scan = scan_project(project, state_dir=tmp_path / "state")
    components = scan.prompt_components
    assert components
    assert not any("ordinary documentation" in c.template for c in components)
    system = next(c for c in components if c.kind == "instruction" and "source-owned" in c.template)
    assert system.source.line == 4  # Definition, not the provider boundary.
    assert system.is_static
    developer = next(c for c in components if c.role == "developer")
    assert not developer.is_static and developer.variables
    assert any("enabled" in u.conditions and "insert 1" in u.operation for u in developer.uses)
    assert all(c.char_count == len(c.template) for c in components)
    schema = next(c for c in components if c.kind == "tool_schema" and '"lookup"' in c.template)
    nested = next(c for c in components if c.template == "A short query.")
    assert nested.kind == "parameter_description" and nested.composition == schema.composition
    assert len({rid for u in schema.uses for rid in u.route_ids}) == 1
    unused = [c for c in components if "Unused tool prose" in c.template]
    assert unused
    run = next(r for r in scan.routes if r.name == "run")
    assert all(run.id not in u.route_ids for c in unused for u in c.uses)
    assert next(c for c in components if "Return a concise" in c.template).source.line == 10
    assert not (project / ".airoute").exists()
    assert build_recipe(run, scan).unresolved


def test_asset_cache_saved_scan_reports_and_cli(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    asset = project / "guide.md"
    asset.write_text("Use only supplied sources. <script>alert(1)</script> ```")
    (project / "app.py").write_text("""from pathlib import Path
GUIDANCE = (Path(__file__).parent / "guide.md").read_text()
def run(text):
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":GUIDANCE}, {"role":"user", "content":text}])
""")
    state = tmp_path / "state"
    first = scan_project(project, state_dir=state)
    warm = scan_project(project, state_dir=state)
    assert warm.files_cached == first.files_scanned
    assert warm.prompt_components == first.prompt_components
    guide = next(c for c in first.prompt_components if "supplied sources" in c.template)
    assert guide.source.file == "guide.md" and guide.source.line == 1
    asset.write_text("Use the changed source instructions.")
    changed = scan_project(project, state_dir=state)
    assert changed.fingerprint != first.fingerprint
    assert any("changed source" in c.template for c in changed.prompt_components)
    assert not any("alert(1)" in c.template for c in changed.prompt_components)
    store = ProjectStore(project, state)
    store.save_scan(first)
    assert store.load_scan().prompt_components == first.prompt_components
    for report in [render_html(first), render_markdown(first)]:
        assert "Source prompt components" in report
        assert "<script>alert(1)</script>" not in report
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in report
        assert "do not sum" in report
    result = CliRunner().invoke(
        app, ["prompts", "--path", str(project), "--state-dir", str(state), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.output)) == len(first.prompt_components)
    recipe = build_recipe(first.routes[0], first)
    assert "prompt_components" not in recipe.model_dump_json()
    assert not (project / ".airoute").exists()


def test_asset_symlink_and_scope_filtering(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "private.md"
    outside.write_text("Do not expose this outside asset.")
    (project / "guide.md").symlink_to(outside)
    code = """from pathlib import Path
SYSTEM_MESSAGE = (Path(__file__).parent / "guide.md").read_text()
def run():
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":SYSTEM_MESSAGE}])
"""
    (project / "app.py").write_text(code)
    (project / "tests").mkdir()
    (project / "tests/test_app.py").write_text(
        'SYSTEM_PROMPT = "Test-only instructions must stay in the test inventory."\n'
    )
    scan = scan_project(project, state_dir=tmp_path / "state")
    assert not any("outside asset" in c.template for c in scan.prompt_components)
    assert "Test-only" not in render_html(scan)
    assert "Test-only" in render_html(scan, scope="all")


@pytest.mark.asyncio
async def test_tui_prompts_has_scope_catalog_and_full_text(tmp_path):
    project = source(tmp_path)
    scan = scan_project(project, state_dir=tmp_path / "state")
    ui = AirouteApp(project, initial_scan=scan, state_dir=tmp_path / "state")
    async with ui.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        ui.action_tab("prompts")
        ui.query_one("#prompt-view", Select).value = "catalog"
        await pilot.pause()
        text = ui.query_one("#prompt-content", TextArea).text
        assert "source-owned" in text and "Unused tool prose" in text
        assert "FULL SOURCE TEXT" in text and "do not sum" in text


def test_imports_aliases_conditional_templates_and_schema_arrays(tmp_path):
    (tmp_path / "prompts.py").write_text(
        'SYSTEM = "Use only facts in the supplied record. Keep the answer brief."\n'
    )
    (tmp_path / "app.py").write_text("""from prompts import SYSTEM as RULES
ALIAS = RULES
def run(enabled, text):
    instruction = "Check every claim." if enabled else "Quote the supplied record."
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":ALIAS}, {"role":"developer", "content":instruction}, {"role":"user", "content":text}], tools=[{"type":"function", "function":{"name":"lookup", "description":"Lookup facts.", "parameters":{"allOf":[{"description":"Nested array schema guidance.", "type":"object"}]}}}])
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    imported = next(c for c in scan.prompt_components if c.template.startswith("Use only facts"))
    assert imported.source.file == "prompts.py" and imported.source.line == 1
    assert imported.is_static
    variants = [c for c in scan.prompt_components if c.role == "developer"]
    assert {c.template for c in variants} == {"Check every claim.", "Quote the supplied record."}
    assert any(
        "enabled" in condition for c in variants for u in c.uses for condition in u.conditions
    )
    assert any(
        c.template == "Nested array schema guidance." and c.kind == "parameter_description"
        for c in scan.prompt_components
    )
    assert build_recipe(scan.routes[0], scan).unresolved


def test_unicode_components_do_not_drop_provider_sites(tmp_path):
    (tmp_path / "app.py").write_text(r"""
def run(text):
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":"Review \ud800 and \ud83d\ude00 carefully."}, {"role":"user", "content":text}])
""")
    first = scan_project(tmp_path, state_dir=tmp_path / "state")
    warm = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert first.files_scanned == warm.files_cached == 1
    assert first.routes and first.routes[0].calls
    assert not any("Could not fully parse" in note for note in first.warnings)
    component = next(c for c in first.prompt_components if c.role == "system")
    assert "\\ud800" in component.template and "😀" in component.template
    assert component.char_count == len(component.template)
    assert component == warm.prompt_components[0]
    assert any("Unpaired surrogate" in note for note in first.warnings)
    assert any("source review required" in use.operation for use in component.uses)


def test_referenced_json_instruction_keeps_asset_source(tmp_path):
    (tmp_path / "prompts.json").write_text(
        json.dumps({"instructions": "Keep source-backed facts separate from assumptions."})
    )
    (tmp_path / "app.py").write_text("""from pathlib import Path
import json
with (Path(__file__).parent / "prompts.json").open() as handle:
    CONFIG = json.load(handle)
def run(text):
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":CONFIG["instructions"]}, {"role":"user", "content":text}])
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    component = next(c for c in scan.prompt_components if "source-backed facts" in c.template)
    assert component.source.file == "prompts.json"
    assert component.is_static


def test_shadowed_import_and_ordinary_instruction_metadata_stay_unknown(tmp_path):
    (tmp_path / "prompts.py").write_text(
        'RULES = "An imported instruction that is shadowed by a function argument."\n'
    )
    (tmp_path / "app.py").write_text("""from prompts import RULES
DOCUMENTATION = {"instructions":"Ordinary package installation instructions.", "system":"macOS"}
def run(RULES):
    return client.responses.create(model="m/a", instructions=RULES, input="Review the supplied text.")
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert not any(
        "Ordinary package" in c.template or c.template == "macOS" for c in scan.prompt_components
    )
    instructions = [c for c in scan.prompt_components if c.kind == "instruction"]
    assert instructions and all(not c.is_static for c in instructions)
    assert not any("An imported instruction" in c.template for c in instructions)


def test_json_tool_asset_keeps_schema_and_description_boundaries(tmp_path):
    (tmp_path / "tools.json").write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Find source facts.",
                        "parameters": {
                            "properties": {
                                "query": {"description": "Use a precise query.", "type": "string"}
                            }
                        },
                    },
                }
            ]
        )
    )
    (tmp_path / "app.py").write_text("""from pathlib import Path
import json
with (Path(__file__).parent / "tools.json").open() as handle:
    TOOLS = json.load(handle)
def run(text):
    return client.chat.completions.create(model="m/a", messages=[{"role":"user", "content":text}], tools=TOOLS)
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    schemas = [c for c in scan.prompt_components if c.kind == "tool_schema"]
    assert len(schemas) == 1
    assert schemas[0].source.file == "tools.json"
    nested = next(c for c in scan.prompt_components if c.template == "Use a precise query.")
    assert nested.composition == schemas[0].composition
    assert nested.source.file == "tools.json" and "query" in nested.source.symbol


def test_literal_template_tokens_and_nested_shadowing_do_not_resolve_imports(tmp_path):
    (tmp_path / "prompts.py").write_text(
        'RULES = "Imported source rules must not replace runtime or literal placeholders."\n'
    )
    (tmp_path / "app.py").write_text("""from prompts import RULES
def outer(RULES):
    def inner():
        return client.responses.create(model="m/a", instructions=RULES, input="text")
    return inner()
def literal():
    return client.responses.create(model="m/a", instructions="Review {{input.RULES}}", input="text")
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    instructions = [c for c in scan.prompt_components if c.kind == "instruction"]
    assert instructions and all(not c.is_static for c in instructions)
    assert not any("Imported source rules" in c.template for c in instructions)
    assert any(c.template == "Review {{input.RULES}}" for c in instructions)


def test_source_aliases_keep_their_declaration_scope_and_location(tmp_path):
    module_text = "Module-owned instructions. Keep the response grounded in supplied sources."
    outer_text = "Outer-owned instructions. Review the supplied evidence before answering."
    unrelated = "Unrelated local prose. " * 60
    (tmp_path / "app.py").write_text(f'''BASE = {module_text!r}
PREFIX = BASE
def route(runtime):
    BASE = {unrelated!r}
    return client.responses.create(model="m/a", instructions=PREFIX + unknown(runtime))
def outer():
    BASE = {outer_text!r}
    PREFIX = BASE
    def inner(runtime):
        BASE = {unrelated!r}
        return client.responses.create(model="m/a", instructions=PREFIX + unknown(runtime))
    return inner
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    instructions = [c for c in scan.prompt_components if c.role == "system"]
    assert not any(unrelated in c.template for c in scan.prompt_components)
    for text, line, symbol, use_symbol in [
        (module_text, 1, "<module>", "route"),
        (outer_text, 7, "outer", "outer.inner"),
    ]:
        fragment = next(c for c in instructions if c.template == text)
        assert (fragment.source.line, fragment.source.symbol) == (line, symbol)
        assert any(u.source.symbol == use_symbol for u in fragment.uses)
        assert any(text in c.template and c.extraction == "source_scaffold" for c in instructions)


def test_rebound_helper_does_not_inherit_module_function_source(tmp_path):
    body = "Module helper instructions. Check the supplied evidence and state assumptions."
    local = "Local helper instructions. Preserve uncertainty and quote supplied sources."
    (tmp_path / "app.py").write_text(f'''def make_rules():
    return {body!r}
def rebound(runtime):
    make_rules = lambda: runtime
    return client.responses.create(model="m/a", instructions=make_rules())
def valid_module():
    return client.responses.create(model="m/a", instructions=make_rules())
def valid_local():
    def make_rules():
        return {local!r}
    return client.responses.create(model="m/a", instructions=make_rules())
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    rebound = next(r for r in scan.routes if r.name == "rebound")
    for component in scan.prompt_components:
        if body in component.template:
            assert not any(u.source.symbol == "rebound" for u in component.uses)
            assert not any(rebound.id in u.route_ids for u in component.uses)
    assert any(
        c.template == body and c.role == "system"
        and any(u.source.symbol == "valid_module" for u in c.uses)
        for c in scan.prompt_components
    )
    assert any(
        c.template == local and c.role == "system"
        and any(u.source.symbol == "valid_local" for u in c.uses)
        for c in scan.prompt_components
    )


def test_import_alias_proof_survives_cache_state_and_exports(tmp_path):
    body = "Genuine imported instructions. Keep the answer grounded in supplied sources."
    (tmp_path / "original.py").write_text(f"RULES = {body!r}\n")
    (tmp_path / "rules.py").write_text('''from original import RULES
SYSTEM = "{{input.RULES}}"
ALIAS = RULES
''')
    (tmp_path / "bridge.py").write_text("from rules import ALIAS\nSYSTEM = ALIAS\n")
    (tmp_path / "app.py").write_text('''from rules import SYSTEM as LITERAL
from bridge import SYSTEM as GENUINE
def literal():
    return client.responses.create(model="m/a", instructions=LITERAL)
def genuine():
    return client.responses.create(model="m/a", instructions=GENUINE)
''')
    state = tmp_path / "state"
    cold = scan_project(tmp_path, state_dir=state)
    warm = scan_project(tmp_path, state_dir=state)
    assert warm.files_cached == cold.files_scanned == 4
    assert warm.prompt_components == cold.prompt_components
    cache = json.loads((state / "cache.json").read_text())
    assert cache["version"] == 21
    initializers = cache["files"]["rules.py"]["data"]["global_name_initializers"]
    assert initializers == {"ALIAS": "RULES"}
    store = ProjectStore(tmp_path, state)
    store.save_scan(cold)
    assert store.load_scan().prompt_components == cold.prompt_components
    for scan in (cold, warm, store.load_scan()):
        literal = next(c for c in scan.prompt_components if c.kind == "instruction"
                       and any(u.source.symbol == "literal" for u in c.uses))
        assert literal.template == "{{input.RULES}}"
        assert (literal.source.file, literal.source.line) == ("rules.py", 2)
        genuine = next(c for c in scan.prompt_components if c.kind == "instruction"
                       and any(u.source.symbol == "genuine" for u in c.uses))
        assert genuine.template == body
        assert (genuine.source.file, genuine.source.line) == ("original.py", 1)
        for exported in (render_markdown(scan), render_html(scan)):
            assert "{{input.RULES}}" in exported and body in exported
    # A pre-fix saved scan must not keep stale provenance visible in CLI exports.
    cold.schema_version = 4
    cold.prompt_components = []
    store.save_scan(cold)
    result = CliRunner().invoke(
        app, ["prompts", "--path", str(tmp_path), "--state-dir", str(state), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert any(c["template"] == "{{input.RULES}}" for c in json.loads(result.output))
    assert store.load_scan().schema_version == 7


def test_oversized_optional_schema_number_keeps_provider_and_normal_schema(tmp_path):
    (tmp_path / "app.py").write_text('''def unused_tool():
    return {"type":"function","function":{"name":"oversized","parameters":{"maxProperties":0x'''
        + "f" * 5000 + '''}}}
def normal_tool():
    return {"type":"function","function":{"name":"normal","description":"Ordinary tool prose.","parameters":{"type":"object","maxProperties":25}}}
def route():
    return client.chat.completions.create(model="vendor/fixed", messages=[], max_tokens=16)
''')
    state = tmp_path / "state"
    cold = scan_project(tmp_path, state_dir=state)
    warm = scan_project(tmp_path, state_dir=state)
    assert cold.files_scanned == warm.files_scanned == 1
    assert cold.routes == warm.routes and cold.routes
    call = cold.routes[0].calls[0]
    assert call.model == "vendor/fixed" and call.parameters["max_tokens"] == 16
    assert cold.prompt_components == warm.prompt_components
    schemas = [c for c in cold.prompt_components if c.kind == "tool_schema"]
    assert len(schemas) == 1 and '"name":"normal"' in schemas[0].template
    assert any("source inventory is partial" in w for w in cold.warnings)
    assert not any("Could not fully parse" in w for w in cold.warnings)
    # Raw unused summaries remain intact; an unencodable cache is optional.
    assert any("cache could not be written" in w for w in cold.warnings)
    assert any("source inventory is partial" in w for w in warm.warnings)


@pytest.mark.parametrize("error", [TypeError, ValueError, OverflowError, RecursionError])
def test_optional_schema_serialization_failure_is_local(tmp_path, monkeypatch, error):
    from airoute import _prompt_components

    (tmp_path / "app.py").write_text('''def unused_tool():
    return {"type":"function","function":{"name":"unused","parameters":{}}}
def route():
    return client.chat.completions.create(model="vendor/fixed", messages=[], max_tokens=16)
''')
    serialize = _prompt_components.json.dumps

    def fail_schema(value, *args, **kwargs):
        if isinstance(value, dict) and value.get("type") == "function":
            raise error("Optional schema encoding failed")
        return serialize(value, *args, **kwargs)

    monkeypatch.setattr(_prompt_components.json, "dumps", fail_schema)
    cold = scan_project(tmp_path, state_dir=tmp_path / "state")
    warm = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert cold.files_scanned == warm.files_cached == 1
    assert cold.routes == warm.routes and cold.routes[0].calls[0].model == "vendor/fixed"
    assert not any(c.kind == "tool_schema" for c in cold.prompt_components)
    assert any("source inventory is partial" in w for w in cold.warnings)


def test_branch_definitions_have_their_own_sources(tmp_path):
    (tmp_path / "app.py").write_text("""def run(flag, text):
    if flag:
        rules = "Check facts."
    else:
        rules = "Quote facts."
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":rules}, {"role":"user", "content":text}])
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    variants = {c.template: c for c in scan.prompt_components if c.role == "system"}
    assert variants["Check facts."].source.line == 3
    assert variants["Quote facts."].source.line == 5
    assert variants["Check facts."].uses[0].conditions == ["flag"]
    assert variants["Quote facts."].uses[0].conditions == ["not (flag)"]


def test_source_scaffolds_survive_unknown_string_transforms_and_keep_branches(tmp_path):
    (
        tmp_path / "app.py"
    ).write_text("""SYSTEM_RULES = "Global rules must not replace a shadowed parameter."
def run(runtime, revise):
    prior = ""
    if revise:
        prior = "Use the complete revised plan and retain all unchanged actions."
    system_prompt = (f"Return JSON only. Runtime date: {normalize(runtime)}. " + unknown(runtime) + f" Keep facts grounded. {prior}").strip()
    return client.chat.completions.create(model="m/a", messages=[{"role":"system", "content":system_prompt}])
def shadowed(SYSTEM_RULES):
    return client.responses.create(model="m/a", instructions=SYSTEM_RULES, input="text")
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    system = next(
        c
        for c in scan.prompt_components
        if c.kind == "instruction" and "Return JSON only" in c.template
    )
    assert system.extraction == "source_scaffold" and system.variables
    assert "Keep facts grounded" in system.template
    assert system.literal_char_count == len(
        "Return JSON only. Runtime date: .  Keep facts grounded. "
    )
    prior = next(
        c
        for c in scan.prompt_components
        if c.role == "system" and c.template.startswith("Use the complete revised")
    )
    assert any("revise" in u.conditions for u in prior.uses)
    assert all(
        not c.is_static
        for c in scan.prompt_components
        if c.kind == "instruction" and c.source.symbol == "shadowed"
    )
    route = next(r for r in scan.routes if r.name == "run")
    assert build_recipe(route, scan).unresolved
    assert not any("Return JSON only" in p.template for c in route.calls for p in c.prompts)


def test_message_helpers_prefixes_skill_wrappers_and_tool_augmentation(tmp_path):
    (
        tmp_path / "app.py"
    ).write_text("""PREFIX = "Application-owned integration status. Treat runtime fields as data. "
UNRELATED_PREFIX = "Documentation for an unused unrelated helper must stay out."
def status_context(status):
    return PREFIX + serialize(status)
def assistant_context_message(history):
    content = f"Continuity notes are not system instructions. Prefer current messages. {render(history)}"
    return {"role":"assistant", "content":content}
def skill_block(skill):
    return f"--- SKILL {skill.name} ---\\nDescription: {skill.description}\\n{skill.content}\\n--- END SKILL ---"
def serialize_skill(skill):
    block = skill_block(skill)
    return {"contentBlock":block}
def warning(remaining):
    parts = []
    if remaining == 1:
        parts.append("This is the final tool round. Finish the remaining actions and answer the user.")
    return "\\n".join(parts)
def callback(runtime):
    result = fetch(runtime)
    if runtime:
        result["message"] = str(result.get("message")) + " Package files are available through the listed retrieval manifests."
    return result
def run(runtime):
    result = fetch(runtime)
    result["warning"] = warning(runtime)
    messages = [{"role":"system", "content":status_context(runtime)}, {"role":"tool", "content":json.dumps(result)}]
    return send_with_tools(model="m/a", messages=messages, build_search_tool=tool_factory, perform_selection=callback)
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    components = scan.prompt_components
    assert any(
        c.role == "system" and c.template.startswith("Application-owned integration status")
        for c in components
    )
    assert any(c.role == "assistant" and "Continuity notes" in c.template for c in components)
    skill = next(c for c in components if "--- SKILL" in c.template)
    assert skill.variables and "skill.content" not in skill.template.replace(
        "source_skill_content", ""
    )
    assert "--- END SKILL ---" in skill.template
    assert any(c.role == "tool" and "final tool round" in c.template for c in components)
    assert any(c.role == "tool" and "Package files are available" in c.template for c in components)
    assert not any("unused unrelated helper" in c.template for c in components)


def test_scaffold_holes_redact_before_identifier_cleanup_and_ignore_metadata(tmp_path):
    credential = "sk-" + "fakecredential" * 3
    source = """DOC = {"contentBlock":"Ordinary documentation must not become a prompt component."}
RULES = "Global source rules must stay out of a shadowed runtime binding."
def run(runtime, RULES):
    instructions = "Check the supplied source facts. " + transform(runtime, CREDENTIAL) + ". Keep the response brief."
    return client.responses.create(model="m/a", instructions=instructions, input=runtime)
def shadowed(RULES):
    return client.responses.create(model="m/a", instructions=RULES, input="text")
""".replace("CREDENTIAL", repr(credential))
    (tmp_path / "app.py").write_text(source)
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    text = scan.model_dump_json() + render_html(scan) + render_markdown(scan)
    assert credential not in text and "fakecredential" not in text
    assert not any("Ordinary documentation" in c.template for c in scan.prompt_components)
    assert not any(
        c.role == "system" and "Global source rules" in c.template for c in scan.prompt_components
    )
    assert any(
        c.extraction == "source_scaffold" and "response brief" in c.template
        for c in scan.prompt_components
    )


def test_format_source_scaffold_counts_literals_without_claiming_runtime_size(tmp_path):
    (tmp_path / "app.py").write_text("""def run(runtime):
    instructions = "Use source {name}: verify claims and cite evidence.".format(**runtime)
    return client.responses.create(model="m/a", instructions=instructions, input=runtime)
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    c = next(c for c in scan.prompt_components if c.kind == "instruction")
    assert c.extraction == "source_scaffold"
    assert "{{input.source_name}}" in c.template
    assert c.literal_char_count == len("Use source : verify claims and cite evidence.")
    assert c.char_count == len(c.template) and not c.is_static
    assert "known literal chars" in render_html(scan).lower()
    assert "known literal chars" in render_markdown(scan).lower()
    assert build_recipe(scan.routes[0], scan).unresolved


def test_large_source_scaffold_is_bounded_and_keeps_runtime_uncertainty(tmp_path):
    prefix = "Review the supplied source facts. " * 7500
    (tmp_path / "app.py").write_text(
        "def run(runtime):\n    instructions = f"
        + repr(prefix + "{runtime}")
        + '\n    return client.responses.create(model="m/a", instructions=instructions, input=runtime)\n'
    )
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert scan.files_scanned == 1 and scan.routes
    c = next(c for c in scan.prompt_components if c.kind == "instruction")
    assert len(c.template) <= 200_000 and c.char_count == len(c.template)
    assert not c.is_static and "source_text_bound" in c.template
    assert c.literal_char_count < c.char_count
    assert any("Prompt component bound" in warning for warning in scan.warnings)
    assert build_recipe(scan.routes[0], scan).unresolved


def test_lambda_comprehension_and_loop_names_do_not_inherit_global_prompt_text(tmp_path):
    (
        tmp_path / "app.py"
    ).write_text("""RULES = "Global prompt prose must not replace scoped runtime content."
def run(values):
    messages = [{"role":"system", "content":RULES} for RULES in values]
    builder = lambda RULES: {"role":"system", "content":RULES}
    for RULES in values:
        messages.append({"role":"system", "content":RULES})
    return client.chat.completions.create(model="m/a", messages=messages)
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert not any(
        c.role == "system" and "Global prompt prose" in c.template for c in scan.prompt_components
    )


def test_shared_fragment_keeps_distinct_conditional_use_sites(tmp_path):
    (
        tmp_path / "app.py"
    ).write_text("""PREFIX = "Application-owned source prefix with a runtime payload. "
def wrapper(runtime):
    return PREFIX + serialize(runtime)
def run(data):
    messages = []
    if data.alpha:
        messages.append({"role":"system", "content":wrapper(data)})
    if data.beta:
        messages.append({"role":"system", "content":wrapper(data)})
    return client.chat.completions.create(model="m/a", messages=messages)
""")
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    prefix = next(
        c
        for c in scan.prompt_components
        if c.kind == "source_fragment" and c.source.line == 1 and c.role == "system"
    )
    uses = [u for u in prefix.uses if u.source.symbol == "run"]
    assert {u.source.line for u in uses} == {7, 9}
    assert any("data.alpha" in u.conditions for u in uses)
    assert any("data.beta" in u.conditions for u in uses)
