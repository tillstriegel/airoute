"""Source-only syntax evidence must not change provider discovery or replay."""

import json

import httpx
import pytest

from airoute.reports import render_html, render_markdown
from airoute.scanner import scan_project
from airoute.storage import ProjectStore


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("HTTP forbidden")

    async def deny_async(*args, **kwargs):
        raise AssertionError("Async HTTP forbidden")

    monkeypatch.setattr(httpx.Client, "send", deny)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny_async)


def test_js_ts_fragments_helpers_aliases_and_lexical_sources(tmp_path):
    (tmp_path / "rules.ts").write_text('''export const BASE = "Source-owned rules. Keep all claims grounded.";
export const LITERAL = "{{input.BASE}}";
export function wrap(title: string, body: string) { return `## ${title}\n${body}\nEnd wrapper.`; }
''')
    (tmp_path / "bridge.ts").write_text('export { BASE as RULES, LITERAL, wrap as frame } from "./rules";\n')
    (tmp_path / "app.tsx").write_text('''import { RULES, LITERAL, frame } from "./bridge";
const ordinary = {title: "A long ordinary UI title must not become a model instruction.", body: "ordinary docs"};
const View = () => <p>Ordinary JSX documentation.</p>;
function run(runtime: string) {
  const messages = [{role:"system", content:RULES}, {role:"user", content:frame("Evidence", runtime)}, {role:"user", content:LITERAL}];
  if (runtime) messages.unshift({role:"developer", content:`Review supplied data: ${runtime}. Keep uncertainty.`});
  return client.chat.completions.create({model:"m/a", messages, max_tokens:16});
}
function shadow(RULES: string) { return {role:"system", content:RULES}; }
function blocks(runtime: string) {
  { const RULES = "Block-local rules with a distinct source location."; sink({role:"system", content:RULES}); }
  return {role:"system", content:RULES};
}
const PROMPT_SHARED_SOURCE_ICON = '<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true">ordinary icon</svg>';
''')
    state = tmp_path / "state"
    cold = scan_project(tmp_path, state_dir=state)
    warm = scan_project(tmp_path, state_dir=state)
    assert warm.files_cached == cold.files_scanned == 3
    assert cold.prompt_components == warm.prompt_components
    components = cold.prompt_components
    owned = next(c for c in components if c.template.startswith("Source-owned"))
    assert (owned.source.file, owned.source.line) == ("rules.ts", 1)
    literal = next(c for c in components if c.template == "{{input.BASE}}")
    assert (literal.source.file, literal.source.line) == ("rules.ts", 2)
    wrapper = next(c for c in components if "Evidence" in c.template and "End wrapper." in c.template)
    assert wrapper.extraction == "source_scaffold" and wrapper.variables
    assert wrapper.literal_char_count == len("## Evidence\n\nEnd wrapper.")
    assert wrapper.source.file == "rules.ts" and wrapper.source.line == 3
    assert not any("ordinary UI" in c.template or "JSX documentation" in c.template for c in components)
    assert not any("ordinary icon" in c.template for c in components)
    assert not any(c.template.startswith("Source-owned") and any(u.source.symbol == "shadow" for u in c.uses) for c in components)
    local = next(c for c in components if c.template.startswith("Block-local"))
    assert local.source.file == "app.tsx" and local.source.line == 11
    developer = next(c for c in components if c.role == "developer")
    assert any(e.operation == "prepend" and e.unit == "messages" for u in developer.uses for e in u.order)
    assert any("runtime" in condition for u in developer.uses for condition in u.conditions)
    assert cold.routes and cold.routes == warm.routes
    store = ProjectStore(tmp_path, state)
    store.save_scan(cold)
    assert store.load_scan().prompt_components == components
    for report in (render_html(cold), render_markdown(cold)):
        assert "End wrapper." in report and "prepend" in report
    assert not (tmp_path / ".airoute").exists()


def test_python_literal_helper_arguments_stay_source_only(tmp_path):
    (tmp_path / "wrappers.py").write_text('''def frame(title, body):
    return f"## {title}\\n{body}\\nEnd wrapper."
''')
    (tmp_path / "app.py").write_text('''from wrappers import frame
def local(title, body):
    return f"Local {title}: {body}. Keep evidence."
def run(runtime):
    return client.responses.create(model="m/a", instructions=frame(title="Evidence", body=runtime), input=local("Facts", runtime))
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert any("## Evidence" in c.template and "End wrapper." in c.template for c in scan.prompt_components)
    local = next(c for c in scan.prompt_components if "Local Facts:" in c.template)
    assert local.source.file == "app.py" and local.source.line == 3
    assert local.source.symbol == "local"
    call = next(c for r in scan.routes for c in r.calls)
    assert all("source_param" not in str(v) for v in call.request.values())


def test_python_order_evidence_is_conditional_and_keeps_units(tmp_path):
    (tmp_path / "app.py").write_text('''PART_ORDER = ("library", "files", "editor")
def insert(history, extra):
    index = len(history) - 1 if history and history[-1].get("role") == "user" else len(history)
    return [*history[:index], *extra, *history[index:]]
def blocks(parts, task):
    grouped = {kind: [] for kind in PART_ORDER}
    ordered = []
    for kind in PART_ORDER:
        ordered.extend(grouped[kind])
    ordered.append({"type":"text", "text":task})
    return ordered
def run(runtime):
    messages = [{"role":"system", "content":"Keep all source claims grounded."}]
    messages.insert(runtime, {"role":"developer", "content":"Review the supplied evidence."})
    return client.chat.completions.create(model="m/a", messages=messages)
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    order = [e for c in scan.prompt_components for u in c.uses for e in u.order]
    assert any(e.relative_position == "before final user message" and e.conditions for e in order)
    assert any(e.relative_position == "end" and e.conditions for e in order)
    assert any(e.index_expression == "runtime" and not e.relative_position for e in order)
    assert any(e.sequence == ["library", "files", "editor"] and e.unit == "text_blocks" for e in order)
    encoded = json.loads(scan.model_dump_json())
    assert encoded["prompt_components"]


def test_referenced_catalog_projection_has_field_proof_and_asset_guards(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    asset = project / "guide.js"
    asset.write_text('''export const FEATURES = Object.freeze([{id:"search",title:"Search",body:"Find supplied facts. <script>data</script>",selectors:["private-selector"],use:runDangerous()}]);
const UI = [{id:"ui",title:"Unreferenced UI",body:"Do not publish this ordinary UI body."}];
''')
    (project / "app.py").write_text('''from pathlib import Path
MARKER = "FEATURES = Object.freeze(["
def parse_features(source):
    raise RuntimeError(MARKER)
def load_features():
    return parse_features((Path(__file__).parent / "guide.js").read_text())
def build_catalog():
    lines = []
    for item in load_features():
        lines.append(f"{item.id}: {item.title} - {item.body}")
    return "\\n".join(lines)
def run():
    catalog = build_catalog()
    return client.responses.create(model="m/a", instructions=f"Catalog data: {catalog}")
''')
    state = tmp_path / "state"
    cold = scan_project(project, state_dir=state)
    warm = scan_project(project, state_dir=state)
    assert warm.files_cached == cold.files_scanned == 2
    data = next(c for c in cold.prompt_components if c.kind == "catalog_data")
    assert data.source.file == "guide.js" and data.source.line == 1
    assert "Find supplied facts" in data.template
    assert not any(x in data.template for x in ("private-selector", "runDangerous", "Unreferenced UI"))
    assert "not runtime catalog size" in data.uses[0].operation
    assert cold.prompt_components == warm.prompt_components
    assert "&lt;script&gt;" in render_html(cold) and "&lt;script&gt;" in render_markdown(cold)
    store = ProjectStore(project, state)
    store.save_scan(cold)
    assert store.load_scan().prompt_components == cold.prompt_components
    asset.write_text(asset.read_text().replace("Find supplied facts", "Review changed facts"))
    changed = scan_project(project, state_dir=state)
    assert any(c.kind == "catalog_data" and "Review changed facts" in c.template for c in changed.prompt_components)
    outside = tmp_path / "outside.js"
    outside.write_text(asset.read_text())
    asset.unlink()
    asset.symlink_to(outside)
    refused = scan_project(project, state_dir=state)
    assert not any(c.kind == "catalog_data" for c in refused.prompt_components)
    assert not (project / ".airoute").exists()


def test_js_bounds_unicode_schema_and_runtime_shadowing(tmp_path):
    (tmp_path / "app.js").write_text(r'''const RULES = "Unrelated module text must not replace callback and local bindings.";
function makeRules() { return "Unrelated function body must not replace a local callback."; }
function run(runtime) {
  const makeRules = () => runtime;
  const tools = [{type:"function",function:{name:"lookup",description:"Find <script>supplied</script> facts.",parameters:{properties:{q:{type:"string",description:"A precise query."}}}}}];
  const messages = [{role:"system",content:makeRules()}, {role:"user",content:`Review \uD83D\uDE00 and \uD800: ${runtime}`}];
  values.map((RULES) => ({role:"system", content:RULES}));
  return client.chat.completions.create({model:"m/a", messages, tools});
}
function buildPrompt(runtime) { return "prefix".repeat(999999999999) + runtime; }
''')
    cold = scan_project(tmp_path, state_dir=tmp_path / "state")
    warm = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert cold.files_scanned == warm.files_cached == 1
    assert cold.routes == warm.routes and cold.routes
    assert not any(c.role == "system" and "Unrelated" in c.template for c in cold.prompt_components)
    nested = next(c for c in cold.prompt_components if c.template == "A precise query.")
    schema = next(c for c in cold.prompt_components if c.kind == "tool_schema")
    assert nested.composition == schema.composition and nested.kind == "parameter_description"
    assert all(c.char_count <= 200_000 for c in cold.prompt_components)
    assert "&lt;script&gt;" in render_html(cold)
    unicode = next(c for c in cold.prompt_components if c.template.startswith("Review"))
    assert "😀" in unicode.template and "\\ud800" in unicode.template


def test_js_rebinding_destructuring_callbacks_and_var_do_not_leak_outer_text(tmp_path):
    (tmp_path / "app.js").write_text('''const RULES = "Global owned rules must not replace local runtime values.";
function rebind(runtime) { let RULES = runtime; if (runtime) RULES = runtime.other; return {role:"system",content:RULES}; }
function destructure(runtime) { const {RULES} = runtime; return {role:"system",content:RULES}; }
function hoisted(runtime) { if (runtime) {var RULES = runtime;} return {role:"system",content:RULES}; }
function catching() { try { dangerous(); } catch (RULES) { sink({role:"system",content:RULES}); } }
function looping(runtime) { for (const RULES of runtime) sink({role:"system",content:RULES}); }
function callback(runtime) { runtime.map(RULES => ({role:"system",content:RULES})); }
function positive() { return {role:"system",content:RULES}; }
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    owned = [c for c in scan.prompt_components if "Global owned" in c.template]
    assert owned and all(u.source.symbol == "positive" for c in owned for u in c.uses)


def test_js_large_literal_stays_bounded_and_repeat_is_never_evaluated(tmp_path):
    prefix = "Keep all evidence grounded. " * 9000
    (tmp_path / "app.js").write_text('function run(runtime) {return client.responses.create({model:"m/a", instructions:' + json.dumps(prefix) + '+ runtime});}\n')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert scan.files_scanned == 1 and scan.routes
    instruction = next(c for c in scan.prompt_components if c.kind == "instruction")
    assert instruction.char_count <= 200_000 and "source_text_bound" in instruction.template
    assert any("source inventory is partial" in w for w in scan.warnings)


def test_unrelated_user_loop_does_not_establish_first_user_position(tmp_path):
    (tmp_path / "app.py").write_text('''def insert(messages, other, content):
    at = 0
    while at < len(messages) and messages[at].get("role") == "system":
        at += 1
    for i in range(at, len(other)):
        if other[i].get("role") == "user":
            at = i + 1
            break
    messages.insert(at, {"role":"system", "content":content})
    return messages
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    orders = [e for c in scan.prompt_components for u in c.uses for e in u.order]
    assert not any(e.relative_position == "after first user message" for e in orders)
    assert not any(e.relative_position == "after leading system messages" for e in orders)


def test_called_js_helper_exposes_guarded_text_sequence(tmp_path):
    (tmp_path / "app.js").write_text('''function stitch(before, body, after) {
    if (!body) return before;
    return [before, body, after].filter(Boolean).join("\\n\\n");
}
function buildPrompt(runtime) { return stitch("Owned prefix", runtime, "Owned suffix"); }
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    orders = [e for c in scan.prompt_components for u in c.uses for e in u.order]
    order = next(e for e in orders if e.sequence == ["before", "body", "after"])
    assert order.unit == "text" and order.source.symbol == "stitch"
    assert any("!body" in c for c in order.conditions)


def test_unused_numeric_helper_metadata_cannot_drop_provider_discovery(tmp_path):
    (tmp_path / "app.py").write_text('TOTAL = 0x' + 'f' * 5000 + ' + 1\ndef run():\n    return client.chat.completions.create(model="m/a", messages=[])\n')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert scan.files_scanned == 1 and scan.routes[0].calls[0].model == "m/a"
    assert not any("Could not fully parse" in w for w in scan.warnings)


def _review_catalog_source(content='f"{item.id}: {item.title} - {item.body}"'):
    return '''from pathlib import Path
MARKER = "FEATURES = Object.freeze(["
def parse_features(source):
    return unknown(MARKER, source)
def load_features():
    return parse_features((Path(__file__).parent / "guide.js").read_text())
def build_catalog():
    lines = []
    for item in load_features():
        alias = item
        lines.append(''' + content + ''')
    return "\\n".join(lines)
def run():
    catalog = build_catalog()
    return client.responses.create(model="m/a", instructions=f"Catalog data: {catalog}")
'''


def test_catalog_projection_enters_only_selected_binding_and_receiver(tmp_path):
    asset = '''export const FEATURES = Object.freeze([{id:"real",title:"Source title",body:"SELECTED_BODY"}]);
function uiRows() { return [{id:"ui",title:"Settings",body:"UNRELATED_UI_BODY"}]; }
'''
    (tmp_path / "guide.js").write_text(asset)
    (tmp_path / "app.py").write_text(_review_catalog_source('f"{alias.id}: {item.title} - {ui.body}"'))
    cold = scan_project(tmp_path, state_dir=tmp_path / "state")
    warm = scan_project(tmp_path, state_dir=tmp_path / "state")
    catalogs = [c for c in cold.prompt_components if c.kind == "catalog_data"]
    assert catalogs and cold.prompt_components == warm.prompt_components
    assert json.loads(catalogs[0].template) == [{"id":"real", "title":"Source title"}]
    (tmp_path / "app.py").write_text(_review_catalog_source())
    positive = scan_project(tmp_path, state_dir=tmp_path / "state")
    catalog = next(c for c in positive.prompt_components if c.kind == "catalog_data")
    assert "SELECTED_BODY" in catalog.template and "UNRELATED_UI_BODY" not in catalog.template
    store = ProjectStore(tmp_path, tmp_path / "state")
    store.save_scan(positive)
    assert store.load_scan().prompt_components == positive.prompt_components
    for exported in (render_html(positive), render_markdown(positive)):
        assert "SELECTED_BODY" in exported and "UNRELATED_UI_BODY" not in exported


def test_empty_catalog_read_is_a_warm_cache_dependency(tmp_path):
    (tmp_path / "app.py").write_text(_review_catalog_source())
    asset = tmp_path / "guide.js"
    asset.write_text("export const FEATURES = Object.freeze([]);\n")
    first = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert not any(c.kind == "catalog_data" for c in first.prompt_components)
    asset.write_text('export const FEATURES = Object.freeze([{id:"real",title:"Source title",body:"Changed source body"}]);\n')
    warm = scan_project(tmp_path, state_dir=tmp_path / "state")
    cold = scan_project(tmp_path, state_dir=tmp_path / "cold-state", use_cache=False)
    assert warm.prompt_components == cold.prompt_components
    assert any(c.kind == "catalog_data" and "Changed source body" in c.template for c in warm.prompt_components)


def test_deep_optional_catalog_preserves_referencing_provider(tmp_path):
    (tmp_path / "app.py").write_text(_review_catalog_source())
    deep = "[" * 1100 + '"deep"' + "]" * 1100
    (tmp_path / "guide.js").write_text('export const FEATURES = Object.freeze([{id:"real",title:' + deep + ',body:"body"}]);\n')
    for cache in (True, True, False):
        scan = scan_project(tmp_path, state_dir=tmp_path / "state", use_cache=cache)
        assert any(r.name == "run" and r.calls[0].model == "m/a" for r in scan.routes)
        assert not any("Could not fully parse app.py" in w for w in scan.warnings)
        assert any("source inventory is partial" in w for w in scan.warnings)


@pytest.mark.parametrize("language", ["js", "py"])
def test_mutated_formal_cannot_bind_original_literal_argument(tmp_path, language):
    if language == "js":
        source = '''function frame(title) { title = transform(title); return `Review ${title}. Keep evidence.`; }
function untouched(title) {return `Valid ${title}. Keep evidence.`;}
function run(runtime) {return client.responses.create({model:"m/a",instructions:frame("KNOWN_CALL_ARGUMENT"),input:untouched("SAFE_LITERAL")});}
'''
    else:
        source = '''def frame(title, body):
    title += body
    return f"Review {title}. Keep evidence."
def untouched(title):
    return f"Valid {title}. Keep evidence."
def run(runtime):
    return client.responses.create(model="m/a",instructions=frame("KNOWN_CALL_ARGUMENT",runtime),input=untouched("SAFE_LITERAL"))
'''
    (tmp_path / ("app." + language)).write_text(source)
    cold = scan_project(tmp_path, state_dir=tmp_path / "state")
    warm = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert cold.prompt_components == warm.prompt_components
    instructions = [c for c in cold.prompt_components if c.role == "system"]
    assert not any("Review KNOWN_CALL_ARGUMENT." in c.template and not c.variables for c in instructions)
    assert any("Review " in c.template and c.variables for c in instructions)
    assert any("Valid SAFE_LITERAL." in c.template for c in cold.prompt_components)


def test_rebound_module_function_is_not_exported_as_original_wrapper(tmp_path):
    (tmp_path / "wrappers.py").write_text('''def frame(title):
    return f"ORIGINAL_WRAPPER {title}. Keep evidence."
frame = runtime_wrapper
def valid(title):
    return f"VALID_WRAPPER {title}. Keep evidence."
''')
    (tmp_path / "app.py").write_text('''from wrappers import frame, valid
def run():
    return client.responses.create(model="m/a",instructions=frame("KNOWN_CALL_ARGUMENT"),input=valid("SAFE_LITERAL"))
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    assert not any("ORIGINAL_WRAPPER KNOWN_CALL_ARGUMENT" in c.template for c in scan.prompt_components)
    assert any("VALID_WRAPPER SAFE_LITERAL" in c.template for c in scan.prompt_components)


def test_conditional_scan_does_not_prove_unconditional_insertion_position(tmp_path):
    (tmp_path / "app.py").write_text('''def run(messages, enabled):
    at = 0
    if enabled:
        while at < len(messages) and messages[at].get("role") == "system":
            at += 1
    messages.insert(at, {"role":"system", "content":"Review supplied source evidence."})
    return client.chat.completions.create(model="m/a",messages=messages)
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    orders = [e for c in scan.prompt_components for u in c.uses for e in u.order]
    assert not any(e.relative_position == "after leading system messages" and not any("enabled" in s for s in e.conditions) for e in orders)
    assert any(e.index_expression == "at" for e in orders)


def test_unrelated_text_block_cannot_type_diagnostic_sequence(tmp_path):
    (tmp_path / "app.py").write_text('''ORDER = ("first", "second")
def run(runtime):
    debug = []
    for label in ORDER:
        debug.append(label)
    blocks = [{"type":"text", "text":runtime}]
    return client.responses.create(model="m/a",input=blocks)
''')
    scan = scan_project(tmp_path, state_dir=tmp_path / "state")
    orders = [e for c in scan.prompt_components for u in c.uses for e in u.order]
    assert not any(e.operation == "sequence" and "debug" in e.target and e.unit == "text_blocks" for e in orders)


@pytest.mark.parametrize("remainder", [1, 5, 20, 26, 27])
def test_fragment_marker_reclaims_budget_and_preserves_unknown(remainder):
    from airoute._fragment_parts import MAX_TEXT, render_parts

    text, literal, bounded = render_parts(["X" * (MAX_TEXT - remainder), {"hole":"runtime"}])
    assert len(text) <= MAX_TEXT and literal <= len(text)
    assert "{{input." in text and text.endswith("}}")
    if bounded:
        assert "source_text_bound" in text


def test_ordering_walk_is_linear_and_has_its_own_disclosed_budget(monkeypatch):
    import ast
    from airoute import _prompt_order
    from airoute._prompt_components import PromptCollector

    counts = []
    for count in (4, 8, 16):
        code = 'ORDER=("a","b")\ndef run(runtime):\n' + ''.join(f' debug{i}=[]\n for label{i} in ORDER:\n  debug{i}.append(label{i})\n' for i in range(count)) + ' blocks=[{"type":"text","text":runtime}]\n return blocks\n'
        collector = PromptCollector("app.py", ast.parse(code))
        original = ast.walk
        walked = [0]
        def tracked(node):
            for child in original(node):
                walked[0] += 1
                yield child
        with monkeypatch.context() as patch:
            patch.setattr(ast, "walk", tracked)
            _prompt_order.python_order(collector)
        counts.append(walked[0])
    assert counts[-1] <= counts[0] * 5 + 16
    assert hasattr(collector, "order_work") and collector.order_work > 0
    budget_before = collector.source_budget
    monkeypatch.setattr(_prompt_order, "ORDER_BUDGET", 8)
    _prompt_order.python_order(collector)
    assert collector.bounded and collector.order_work <= 8
    assert collector.source_budget == budget_before
