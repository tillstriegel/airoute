from airoute.models import CallSite, PromptPart, Route, SourceRef
from airoute.rules import audit_route


def route_for(
    *, name="summarize", prompts=None, parameters=None, kind="chat", context=None, loop_depth=0
):
    ref = SourceRef(file="app.py", line=10, symbol=name)
    call = CallSite(
        id="call_test",
        source=ref,
        callee="client.chat.completions.create",
        model="m/test",
        kind=kind,
        prompts=prompts or [],
        parameters=parameters or {},
        context_sources=context or [],
        loop_depth=loop_depth,
    )
    return Route(id="test", name=name, entrypoint=ref, calls=[call])


def test_cache_finding_requires_substantial_static_suffix():
    long = PromptPart(role="system", template="{{input.request_id}} " + "Rules. " * 300)
    findings = audit_route(route_for(prompts=[long], parameters={"max_tokens": 100}))
    cache = next(f for f in findings if f.rule_id == "cache.unstable_prefix")
    assert cache.evidence == "estimated"
    short = PromptPart(role="user", template="{{input.question}}")
    assert not any(
        f.rule_id == "cache.unstable_prefix"
        for f in audit_route(route_for(prompts=[short], parameters={"max_tokens": 100}))
    )


def test_duplicate_instruction_evidence_and_bounded_history():
    guide = "Always preserve the facts. " * 100
    route = route_for(
        prompts=[
            PromptPart(role="system", template=guide),
            PromptPart(template=guide + " {{input.history}}"),
        ],
        parameters={"max_tokens": 100},
        context=["history[-12:]"],
    )
    findings = audit_route(route)
    assert any(f.rule_id == "context.duplicate" and f.evidence == "code" for f in findings)
    assert not any(f.rule_id == "context.history_growth" for f in findings)


def test_large_output_ceiling_not_presented_as_billed_cost():
    findings = audit_route(
        route_for(
            name="classify_topic", parameters={"reasoning_effort": "high", "max_tokens": 4096}
        )
    )
    output = next(f for f in findings if f.rule_id == "output.classifier")
    assert "not itself a billed cost" in output.description
    assert output.evidence == "estimated"
    assert any(f.rule_id == "reasoning.classifier" for f in findings)


def test_image_rules_use_accepted_image_economics():
    findings = audit_route(
        route_for(kind="image", parameters={"n": 4, "size": "1536x1024", "quality": "high"})
    )
    assert {f.rule_id for f in findings} == {"image.variants", "image.quality_budget"}
    assert all(f.evidence == "estimated" for f in findings)
    assert any("accepted image" in f.recommendation for f in findings)


def test_clean_bounded_request_does_not_receive_generic_model_warning():
    route = route_for(
        prompts=[
            PromptPart(role="system", template="Summarize faithfully."),
            PromptPart(template="{{input.document}}"),
        ],
        parameters={"max_tokens": 256, "temperature": 0},
    )
    assert audit_route(route) == []


def test_unrelated_source_words_are_not_payload_growth_evidence():
    route = route_for(
        prompts=[PromptPart(template="Summarize the supplied text.")],
        parameters={"max_tokens": 64},
        context=["audit_history = database.all_documents()"],
    )
    assert not any(item.rule_id.startswith("context.") for item in audit_route(route))
