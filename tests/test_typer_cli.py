import re

from typer.testing import CliRunner  # noqa: E402

import QuizGenerator.typer_cli as typer_cli  # noqa: E402

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def test_typer_generate_command_invokes_core_functions(monkeypatch):
    captured = {}

    def _fake_configure(**kwargs):
        captured["runtime"] = kwargs

    def _fake_deps(**kwargs):
        captured["deps"] = kwargs

    def _fake_clear():
        captured["cleared"] = True

    def _fake_generate_quiz(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(typer_cli, "_configure_runtime", _fake_configure)
    monkeypatch.setattr(typer_cli, "_ensure_dependencies", _fake_deps)
    monkeypatch.setattr(typer_cli.PerformanceTracker, "clear_metrics", _fake_clear)
    monkeypatch.setattr(typer_cli, "generate_quiz", _fake_generate_quiz)

    runner = CliRunner()
    result = runner.invoke(typer_cli.app, [
        "generate", "--yaml", "quiz.yaml", "--num-pdfs", "2",
        "--qti-variations", "10", "--qti-group-variations", "--qti-pick-count", "3",
    ])

    assert result.exit_code == 0
    assert captured["args"] == ("quiz.yaml",)
    assert captured["deps"] == {"use_typst": True}
    assert captured["cleared"] is True
    assert captured["kwargs"]["num_pdfs"] == 2
    assert captured["kwargs"]["consistent_pages"] is True
    assert captured["kwargs"]["use_typst"] is True
    assert captured["kwargs"]["qti_variations"] == 10
    assert captured["kwargs"]["qti_group_variations"] is True
    assert captured["kwargs"]["qti_pick_count"] == 3


def test_typer_handles_quizgen_error(monkeypatch):
    monkeypatch.setattr(typer_cli, "_configure_runtime", lambda **kwargs: None)

    def _raise_error(**kwargs):
        raise typer_cli.QuizGenError("synthetic failure")

    monkeypatch.setattr(typer_cli, "_ensure_dependencies", _raise_error)

    runner = CliRunner()
    result = runner.invoke(typer_cli.app, ["deps"])

    assert result.exit_code == 1
    assert "synthetic failure" in result.output


def test_typer_rejects_underscore_flag_names():
    runner = CliRunner()
    result = runner.invoke(
        typer_cli.app,
        ["generate", "--yaml", "quiz.yaml", "--num_pdfs", "1"],
    )

    assert result.exit_code != 0
    plain_output = _strip_ansi(result.output)
    assert "--num_pdfs" in plain_output
    assert "No such option:" in plain_output or "Did you mean" in plain_output
    assert "--num-pdfs" in plain_output


def test_banks_status_is_read_only_and_expands_env(monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    configure = Mock()
    monkeypatch.setattr(typer_cli, "_configure_runtime", configure)
    canvas = Mock()
    monkeypatch.setattr(typer_cli, "CanvasInterface", Mock(return_value=canvas))
    prepare = Mock()
    monkeypatch.setattr("QuizGenerator.question_banks.prepare_question_banks", prepare)
    status = Mock(return_value=[{
        "quiz": "Review", "question": "QLearning", "action": "create",
        "count": 0, "required": 100, "bank_id": None, "reason": None,
        "title": "0.34.0 : cst463.rl.q-learning : num_steps=5",
        "configuration": {"num_steps": 5},
    }])
    monkeypatch.setattr("QuizGenerator.question_banks.question_bank_status", status)
    result = CliRunner().invoke(typer_cli.app, [
        "banks", "--status", "--yaml", "quiz.yaml", "--course-id", "33852",
    ])
    assert result.exit_code == 0, result.output
    prepare.assert_not_called()
    status.assert_called_once_with("quiz.yaml", canvas.get_course.return_value.course, size=100)
    assert "create" in result.output
    assert '"num_steps": 5' in result.output
    assert configure.call_args.kwargs["env"] == str(Path.home() / ".env")


def test_banks_audit_without_yaml_exports_inventory_even_when_incomplete(monkeypatch, tmp_path):
    import json
    from unittest.mock import Mock

    monkeypatch.setattr(typer_cli, "_configure_runtime", Mock())
    canvas = Mock()
    monkeypatch.setattr(typer_cli, "CanvasInterface", Mock(return_value=canvas))
    prepare = Mock()
    monkeypatch.setattr("QuizGenerator.question_banks.prepare_question_banks", prepare)
    report = {"schema_version": 1, "complete": False, "course_id": 33852,
              "errors": [{"stage": "groups", "quiz_id": 7, "message": "forbidden"}]}
    audit = Mock(return_value=report)
    monkeypatch.setattr("QuizGenerator.bank_audit.audit_question_banks", audit)
    monkeypatch.setattr("QuizGenerator.bank_audit.format_bank_audit", lambda _: "Bank audit INCOMPLETE")
    path = tmp_path / "audit.json"
    result = CliRunner().invoke(typer_cli.app, [
        "banks", "--audit", "--course-id", "33852", "--json-output", str(path),
    ])
    assert result.exit_code == 1
    assert "INCOMPLETE" in result.output
    assert json.loads(path.read_text()) == report
    audit.assert_called_once_with(canvas.get_course.return_value.course, minimum_size=100)
    prepare.assert_not_called()
    report["complete"] = True
    assert CliRunner().invoke(typer_cli.app, ["banks", "--audit", "--course-id", "33852"]).exit_code == 0


def test_banks_invalid_modes_fail_before_connecting(monkeypatch):
    from unittest.mock import Mock

    connect = Mock()
    monkeypatch.setattr(typer_cli, "CanvasInterface", connect)
    for extra in ([], ["--audit", "--status"], ["--audit", "--yaml", "quiz.yaml"],
                  ["--yaml", "quiz.yaml", "--json-output", "audit.json"]):
        result = CliRunner().invoke(typer_cli.app, ["banks", "--course-id", "33852", *extra])
        assert result.exit_code == 1, result.output
    connect.assert_not_called()
