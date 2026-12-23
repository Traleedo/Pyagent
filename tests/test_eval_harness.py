"""M9.3 eval harness tests — fully scripted, zero API cost."""

import json

import pytest

from pyagent.eval import (
    EvalCase,
    EvalRunner,
    all_of,
    any_of,
    contains,
    equals,
    file_contains,
    file_created,
    matches_regex,
    non_empty,
    run_eval,
)


def test_runner_aggregates_pass_rate_and_order():
    cases = [
        EvalCase(id="c1", task="2+2", checker=lambda out, case: out == "4"),
        EvalCase(id="c2", task="capital of France", checker=lambda out, case: "Paris" in out),
        EvalCase(id="c3", task="fail me", checker=lambda out, case: False),
    ]

    def scripted_runner(task):
        return {"2+2": "4", "capital of France": "The capital is Paris."}[task]

    report = run_eval(cases, scripted_runner, name="smoke")
    assert report.name == "smoke"
    assert report.passed_count == 2
    assert report.pass_rate == pytest.approx(2 / 3)
    assert [v.case_id for v in report.verdicts] == ["c1", "c2", "c3"]
    assert all(v.duration >= 0 for v in report.verdicts)


def test_runner_exception_is_failed_case_with_reason():
    def exploding_runner(task):
        raise RuntimeError("provider down")

    report = run_eval([EvalCase(id="x", task="t", checker=non_empty())], exploding_runner)
    verdict = report.verdicts[0]
    assert verdict.passed is False
    assert "RuntimeError" in verdict.reason and "provider down" in verdict.reason
    assert report.passed_count == 0


def test_checker_exception_is_failed_case_not_crash():
    def bad_checker(output, case):
        raise ValueError("buggy checker")

    report = run_eval([EvalCase(id="x", task="t", checker=bad_checker)], lambda t: "anything")
    verdict = report.verdicts[0]
    assert verdict.passed is False
    assert "ValueError" in verdict.reason


def test_report_render_and_save(tmp_path):
    cases = [
        EvalCase(id="ok", task="t", checker=equals("good")),
        EvalCase(id="bad", task="t", checker=contains("missing marker")),
    ]
    report = run_eval(cases, lambda t: "good", name="render")
    text = report.render_text()
    assert "1/2 passed" in text
    assert "[PASS] ok" in text
    assert "[FAIL] bad" in text and "missing marker" not in text  # reason empty for plain False

    path = tmp_path / "history" / "render.json"
    report.save_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["passed"] == 1 and data["total"] == 2
    assert data["cases"][0]["case_id"] == "ok"


def test_rule_checkers():
    assert contains("Paris")("The capital is PARIS.", None) is True
    assert contains("Paris", case_sensitive=True)("paris", None) is False
    assert matches_regex(r"\b\d{3}\b")("code 404 here", None) is True
    assert equals("exact")("exact", None) is True and equals("exact")("nope", None) is False
    assert non_empty()("  ", None) is False and non_empty()("x", None) is True


def test_file_checkers(tmp_path):
    target = tmp_path / "out" / "result.txt"
    assert file_created(target)(None, None) is False
    target.parent.mkdir(parents=True)
    target.write_text("hello eval", encoding="utf-8")
    assert file_created(target)(None, None) is True
    assert file_contains(target, "hello")(None, None) is True
    assert file_contains(target, "nope")(None, None) is False


def test_composition_checkers(tmp_path):
    both = all_of([contains("A"), contains("B")])
    either = any_of([contains("A"), contains("B")])
    assert both("A and B", None) is True
    assert both("A only", None) is False
    assert either("A only", None) is True
    assert either("C", None) is False


def test_runner_receives_case_task_verbatim():
    seen = []

    def recording_runner(task):
        seen.append(task)
        return "ok"

    run_eval([EvalCase(id="i1", task="the exact task", checker=equals("ok"))], recording_runner)
    assert seen == ["the exact task"]


def test_eval_runner_reusable_for_multiple_sweeps():
    runner = EvalRunner(lambda t: "stable", name="repeat")
    cases = [EvalCase(id=f"c{i}", task=t, checker=contains("stable")) for i, t in enumerate(["a", "b", "c"])]
    first = runner.run(cases)
    second = runner.run(cases)
    assert first.passed_count == 3 and second.passed_count == 3
    assert first is not second  # fresh report per sweep
