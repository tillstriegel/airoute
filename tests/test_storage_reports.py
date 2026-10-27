import pytest

from airoute.models import Finding, Recipe, Route, RunOptions, RunRecord, ScanResult, SourceRef
from airoute.reports import _comparison, render_html, render_markdown
from airoute.storage import ProjectStore


def test_project_records_round_trip_and_ids_cannot_escape(tmp_path):
    store = ProjectStore(tmp_path)
    recipe = Recipe(name="Review", route_id="../../outside", steps=[], cases=[])
    path = store.save_recipe(recipe)
    assert path.resolve().is_relative_to((tmp_path / ".airoute").resolve())
    assert store.load_recipe(recipe.route_id) == recipe
    assert store.load_recipe(path) == recipe
    assert not (tmp_path.parent / "outside.json").exists()


def test_symlinked_state_directory_cannot_redirect_writes(tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (tmp_path / ".airoute").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        ProjectStore(tmp_path).save_scan(ScanResult(project_root=str(tmp_path)))
    assert not list(outside.iterdir())


def test_reports_escape_untrusted_source_and_do_not_invent_measurements():
    attack = '</summary><script>alert("x")</script>'
    source = SourceRef(file="routes.py", line=10)
    finding = Finding(
        id="one",
        rule_id="context",
        title=attack,
        description=attack,
        recommendation="Bound history",
        source=source,
    )
    scan = ScanResult(
        project_root=attack,
        routes=[Route(id="test", name=attack, entrypoint=source, findings=[finding])],
    )
    rendered = render_html(scan)
    assert attack not in rendered
    assert "&lt;script&gt;" in rendered
    assert "No experiments yet" in rendered
    md = render_markdown(scan)
    assert "no measured savings" in md


def test_interrupted_temp_record_is_ignored_and_corrupt_run_is_visible(tmp_path):
    store = ProjectStore(tmp_path)
    directory = store._directory("runs", create=True)
    (directory / ".partial.tmp").write_text("{")
    (directory / "broken.json").write_text("{")
    with pytest.warns(UserWarning, match="Skipped unreadable"):
        assert store.list_runs() == []


@pytest.mark.parametrize(
    "candidate_rate,status,expected",
    [
        (1.0, "completed", "50.0% lower"),
        (0.8, "completed", "smaller share"),
        (1.0, "budget_exhausted", "did not complete"),
        (None, "completed", "not available"),
    ],
)
def test_savings_report_requires_completed_quality_comparison(candidate_rate, status, expected):
    run = RunRecord(
        id="sample",
        recipe_name="fixture",
        route_id="fixture",
        options=RunOptions(dry_run=False),
        status=status,
        summary={
            "variants": {
                "baseline": {
                    "cost_per_acceptable_result_usd": 0.1,
                    "quality_pass_rate": 1.0,
                    "quality_unverified_routes": 0,
                },
                "candidate": {
                    "cost_per_acceptable_result_usd": 0.05,
                    "quality_pass_rate": candidate_rate,
                    "quality_unverified_routes": 0,
                },
            }
        },
    )
    _, note = _comparison(run)
    assert expected in note
