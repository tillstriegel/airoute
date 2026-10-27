from airoute.models import CallSite, PromptPart, Route, SourceRef
from airoute.planner import build_recipe
from airoute.runner import render_template


def test_recipe_keeps_source_and_inputs_but_excludes_transport_secrets():
    source = SourceRef(file="app.py", line=12, symbol="summarize")
    call = CallSite(
        id="call_a",
        source=source,
        callee="client.chat.completions.create",
        model="vendor/current",
        prompts=[PromptPart(template="Summarize {{input.document}}")],
        request={"headers": {"Authorization": "secret"}, "base_url": "https://private.example"},
        parameters={"max_tokens": 300},
    )
    result = build_recipe(Route(id="summary", name="Summary", entrypoint=source, calls=[call]))
    assert result.unresolved == []
    assert len(result.cases) == 3
    assert result.steps[0].source == source
    assert result.steps[0].model == "vendor/current"
    assert "secret" not in result.model_dump_json()
    assert len(result.cases[2].variables["document"]) > len(result.cases[0].variables["document"])
    assert result.cases[0].checks[-1].kind == "human"


def test_dynamic_loops_branches_and_unknown_requests_stay_unresolved():
    source = SourceRef(file="app.py")
    call = CallSite(
        id="call_a",
        source=source,
        callee="request",
        conditions=["enabled"],
        loop_depth=1,
        unresolved=["runtime-generated payload"],
    )
    result = build_recipe(Route(id="a", name="A", entrypoint=source, calls=[call]))
    assert any("loop" in issue for issue in result.unresolved)
    assert any("branch" in issue for issue in result.unresolved)
    assert any("runtime-generated" in issue for issue in result.unresolved)


def test_nested_input_fixture_and_dependencies_are_reconstructed():
    source = SourceRef(file="app.py")
    first = CallSite(
        id="call_a",
        source=source,
        callee="create",
        prompts=[PromptPart(template="{{input.settings.document}}")],
    )
    second = CallSite(
        id="call_b",
        source=source,
        callee="create",
        prompts=[PromptPart(template="{{steps.call_a.output}}")],
    )
    result = build_recipe(Route(id="a", name="A", entrypoint=source, calls=[first, second]))
    assert result.steps[1].depends_on == ["call_a"]
    assert isinstance(
        render_template(result.steps[0].request, {"input": result.cases[0].variables}), dict
    )


def test_untranslated_sdk_options_block_a_changed_baseline():
    source = SourceRef(file="google_app.py")
    call = CallSite(
        id="call_a",
        source=source,
        callee="generate_content",
        request={
            "model": "google/model",
            "contents": "Translate this",
            "config": {
                "system_instruction": "Answer in German",
                "response_mime_type": "application/json",
            },
        },
    )
    result = build_recipe(Route(id="a", name="A", entrypoint=source, calls=[call]))
    assert result.steps[0].request["messages"] == [{"role": "user", "content": "Translate this"}]
    assert any("config" in issue and "translation" in issue for issue in result.unresolved)
