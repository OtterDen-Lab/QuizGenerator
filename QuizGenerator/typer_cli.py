#!/usr/bin/env python
"""
Typer front-end for quizgen.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import typer
from dotenv import load_dotenv
from lms_interface.canvas_interface import CanvasInterface

from QuizGenerator import enable_debug_logging, is_debug_enabled
from QuizGenerator.canvas_import import export_canvas_quiz_to_yaml
from QuizGenerator.generate import (
    QuizGenError,
    _check_dependencies,
    _get_cli_version,
    explain_registered_tags,
    generate_practice_quizzes,
    generate_quiz,
    list_registered_tags,
    test_all_questions,
)
from QuizGenerator.generation.contentast import Answer
from QuizGenerator.generation.performance import PerformanceTracker

app = typer.Typer(
    add_completion=True,
    no_args_is_help=True,
    help="QuizGenerator CLI.",
)
tags_app = typer.Typer(
    no_args_is_help=True,
    help="Inspect tag coverage and classification for registered questions.",
)
app.add_typer(tags_app, name="tags")

def _version_callback(value: bool) -> None:
    if not value:
        return
    typer.echo(f"quizgen {_get_cli_version()}")
    raise typer.Exit()


@app.callback()
def _app_callback(
    version: bool = typer.Option(
        False,
        "--version",
        is_eager=True,
        callback=_version_callback,
        help="Show version and exit.",
    ),
) -> None:
    del version


@contextmanager
def _quizgen_error_boundary():
    try:
        yield
    except QuizGenError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

def _configure_runtime(
    *,
    env: str,
    debug: bool,
    allow_generator: bool = False,
    float_tolerance: float | None = None,
    max_backoff_attempts: int | None = None,
) -> None:
    load_dotenv(env)
    if is_debug_enabled(debug):
        enable_debug_logging()
    if allow_generator:
        os.environ["QUIZGEN_ALLOW_GENERATOR"] = "1"
    if float_tolerance is not None:
        if float_tolerance < 0:
            raise QuizGenError("float_tolerance must be non-negative.")
        Answer.DEFAULT_FLOAT_TOLERANCE = float_tolerance
    if max_backoff_attempts is not None and max_backoff_attempts < 1:
        raise QuizGenError("max_backoff_attempts must be >= 1.")

def _ensure_dependencies(*, use_typst: bool) -> None:
    ok, missing = _check_dependencies(
        require_typst=use_typst,
        require_latex=not use_typst,
    )
    if not ok:
        raise QuizGenError("\n".join(missing))

@app.command("generate")
def generate_command(
    quiz_yaml: str = typer.Option(..., "--yaml", help="Path to quiz YAML configuration."),
    num_pdfs: int = typer.Option(0, "--num-pdfs", min=0, help="How many PDF quizzes to create."),
    num_htmls: int = typer.Option(
        0,
        "--num-htmls",
        min=0,
        help="How many standalone HTML review documents to create.",
    ),
    num_canvas: int = typer.Option(
        0, "--num-canvas", min=0, help="How many variations to upload to Canvas."
    ),
    canvas_banks: bool = typer.Option(False, "--canvas-banks", help="Reuse versioned banks for premade question configurations."),
    bank_size: int = typer.Option(100, "--bank-size", min=1, help="Minimum candidates per versioned bank (default: 100)."),
    body_length: int | None = typer.Option(
        None,
        "--body-length",
        min=0,
        help="Pad every Canvas question body to this rendered HTML length.",
    ),
    explanation_length: int | None = typer.Option(
        None,
        "--explanation-length",
        min=0,
        help="Pad every Canvas explanation to this rendered HTML length.",
    ),
    suppress: str | None = typer.Option(
        None,
        "--suppress",
        "--supress",
        help="Comma-separated Canvas payload parts to suppress: body, explanation, answers.",
    ),
    canvas_upload_workers: int | None = typer.Option(
        None,
        "--canvas-upload-workers",
        min=1,
        help="Concurrent Canvas question uploads; use 1 to avoid rate-limit bursts.",
    ),
    iframe_variations: int = typer.Option(
        0,
        "--iframe-variations",
        min=0,
        help="How many bare iframe YAML variants to write per question.",
    ),
    qti_variations: int = typer.Option(
        0,
        "--qti-variations",
        min=0,
        help="Generate this many deterministic Canvas QTI candidates per question.",
    ),
    qti_upload: bool = typer.Option(
        False,
        "--qti-upload",
        help="Upload the generated Canvas QTI package to --course-id.",
    ),
    qti_group_variations: bool = typer.Option(
        False,
        "--qti-group-variations",
        help="Experimental: put each question's QTI variations in a selection group.",
    ),
    qti_pick_count: int = typer.Option(
        1,
        "--qti-pick-count",
        min=1,
        help="Questions to select per QTI variation group (default: 1). Requires --qti-group-variations.",
    ),
    date_stamp: bool = typer.Option(
        False,
        "--date-stamp",
        help="Append the current month and year to Canvas QTI question titles.",
    ),
    iframe_output_dir: str | None = typer.Option(
        None,
        "--iframe-output-dir",
        help="Directory to recreate with qNN/vNNN iframe YAML files.",
    ),
    seed: int | None = typer.Option(None, "--seed", help="Random seed for quiz generation."),
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
    prod: bool = typer.Option(False, "--prod", help="Use production Canvas environment."),
    course_id: int | None = typer.Option(None, "--course-id", help="Canvas course ID."),
    delete_assignment_group: bool = typer.Option(
        False,
        "--delete-assignment-group",
        help="Delete existing assignment group before upload.",
    ),
    quiet: bool = typer.Option(False, "--quiet", help="Disable progress bars."),
    latex: bool = typer.Option(False, "--latex", help="Use LaTeX instead of Typst."),
    typst_measurement: bool = typer.Option(
        False, "--typst-measurement", help="Enable Typst measurement."
    ),
    consistent_pages: bool = typer.Option(
        False, "--consistent-pages", help="Keep page counts consistent."
    ),
    layout_samples: int = typer.Option(10, "--layout-samples", min=1, help="Layout samples."),
    layout_safety_factor: float = typer.Option(
        1.1, "--layout-safety-factor", min=0.1, help="Safety multiplier for heights."
    ),
    optimize_space: bool = typer.Option(
        False, "--optimize-space", help="Deprecated; questions always retain input order."
    ),
    embed_images_typst: bool = typer.Option(
        True,
        "--embed-images-typst/--no-embed-images-typst",
        help="Embed images in Typst output.",
    ),
    show_pdf_aids: bool = typer.Option(
        True,
        "--pdf-aids/--no-pdf-aids",
        help="Render optional PDF scaffolding aids.",
    ),
    allow_generator: bool = typer.Option(
        False,
        "--allow-generator",
        help="Enable FromGenerator questions (executes Python from YAML).",
    ),
    max_backoff_attempts: int | None = typer.Option(
        None, "--max-backoff-attempts", min=1, help="Max attempts for backoff."
    ),
    float_tolerance: float | None = typer.Option(
        None, "--float-tolerance", min=0.0, help="Default float answer tolerance."
    ),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(
            env=env,
            debug=debug,
            allow_generator=allow_generator,
            float_tolerance=float_tolerance,
            max_backoff_attempts=max_backoff_attempts,
        )
        if (num_canvas > 0 or qti_upload) and course_id is None:
            raise QuizGenError("Missing --course-id for Canvas upload. Example: --course-id 12345")
        suppress_parts = {
            part.strip().lower()
            for part in (suppress or "").split(",")
            if part.strip()
        }
        invalid_suppress_parts = suppress_parts - {"body", "explanation", "answers"}
        if invalid_suppress_parts:
            invalid = ", ".join(sorted(invalid_suppress_parts))
            raise QuizGenError(
                "Invalid --suppress value(s): "
                f"{invalid}. Choose from: body, explanation, answers."
            )
        use_typst = not latex
        if num_pdfs > 0:
            _ensure_dependencies(use_typst=use_typst)
        PerformanceTracker.clear_metrics()
        generate_quiz(
            quiz_yaml,
            num_pdfs=num_pdfs,
            num_htmls=num_htmls,
            num_canvas=num_canvas,
            canvas_banks=canvas_banks,
            bank_size=bank_size,
            use_prod=prod,
            course_id=course_id,
            delete_assignment_group=delete_assignment_group,
            use_typst=use_typst,
            use_typst_measurement=typst_measurement,
            base_seed=seed,
            env_path=env,
            consistent_pages=consistent_pages or num_pdfs > 1,
            layout_samples=layout_samples,
            layout_safety_factor=layout_safety_factor,
            embed_images_typst=embed_images_typst,
            show_pdf_aids=show_pdf_aids,
            optimize_layout=optimize_space,
            max_backoff_attempts=max_backoff_attempts,
            quiet=quiet,
            iframe_variations=iframe_variations,
            iframe_output_dir=iframe_output_dir,
            qti_variations=qti_variations,
            qti_upload=qti_upload,
            qti_group_variations=qti_group_variations,
            qti_pick_count=qti_pick_count,
            date_stamp=date_stamp,
            body_length=body_length,
            explanation_length=explanation_length,
            canvas_suppress_parts=suppress_parts,
            canvas_upload_workers=canvas_upload_workers,
        )

@app.command("banks")
def banks_command(
    quiz_yaml: str | None = typer.Option(None, "--yaml", help="Quiz definition whose banks to prepare or inspect."),
    course_id: int = typer.Option(..., "--course-id"),
    bank_size: int = typer.Option(100, "--bank-size", min=1),
    prod: bool = typer.Option(False, "--prod", help="Use production Canvas."),
    env: str = typer.Option("~/.env", "--env"),
    debug: bool = typer.Option(False, "--debug"),
    status: bool = typer.Option(False, "--status", help="Read-only: show which banks would be reused, created, or grown."),
    audit: bool = typer.Option(False, "--audit", help="Read-only: inventory all course banks, quiz usage, and roll-forward candidates; no YAML required."),
    json_output: Path | None = typer.Option(None, "--json-output", help="Save the audit inventory or roll-forward plan/journal as JSON."),
    roll_forward: bool = typer.Option(False, "--roll-forward", help="Review one batch of bank-group replacements in unpublished quizzes."),
    quiz_ids: list[int] | None = typer.Option(None, "--quiz-id", help="Limit roll-forward to these quiz IDs; repeat to select several."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan roll-forward without asking for approval or writing to Canvas."),
) -> None:
    """Prepare banks, audit usage, or review unpublished quiz roll-forward."""
    from QuizGenerator.bank_roll_forward import RollForwardError
    from QuizGenerator.qti_export import QtiExportError, QtiUploadError
    from QuizGenerator.question_banks import (
        prepare_question_banks,
        question_bank_status,
    )

    with _quizgen_error_boundary():
        if sum((status, audit, roll_forward)) > 1:
            raise QuizGenError("Choose one of --status, --audit, or --roll-forward.")
        if not (audit or roll_forward) and quiz_yaml is None:
            raise QuizGenError("--yaml is required unless --audit or --roll-forward is used.")
        if (audit or roll_forward) and quiz_yaml is not None:
            raise QuizGenError("Course audit/roll-forward scans existing quizzes; omit --yaml.")
        if json_output is not None and not (audit or roll_forward):
            raise QuizGenError("--json-output requires --audit or --roll-forward.")
        if (quiz_ids or dry_run) and not roll_forward:
            raise QuizGenError("--quiz-id and --dry-run require --roll-forward.")
        env = str(Path(env).expanduser())
        _configure_runtime(env=env, debug=debug)
        canvas = CanvasInterface(prod=prod, env_path=env)
        course = canvas.get_course(course_id=course_id)
        try:
            if roll_forward:
                _roll_forward_banks(course.course, bank_size=bank_size, quiz_ids=quiz_ids,
                                    dry_run=dry_run, json_output=json_output)
            elif audit:
                from QuizGenerator.bank_audit import (
                    audit_question_banks,
                    format_bank_audit,
                )
                report = audit_question_banks(course.course, minimum_size=bank_size)
                typer.echo(format_bank_audit(report))
                if json_output is not None:
                    destination = json_output.expanduser()
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    typer.echo(f"Wrote audit inventory to {destination}")
                if not report["complete"]:
                    raise QuizGenError("Bank audit is incomplete; see the reported errors.")
            elif status:
                rows = question_bank_status(quiz_yaml, course.course, size=bank_size)
                typer.echo("Quiz\tQuestion\tAction\tCount/Required\tBank ID\tBank / Reason")
                for row in rows:
                    typer.echo("\t".join(str(value) for value in (
                        row["quiz"], row["question"], row["action"],
                        f"{row['count']}/{row['required']}",
                        row["bank_id"] if row["bank_id"] is not None else "-",
                        row["reason"] or row["title"],
                    )))
                    if row["configuration"]:
                        typer.echo("  Configuration: " + json.dumps(row["configuration"], sort_keys=True))
            else:
                prepare_question_banks(quiz_yaml, course.course, size=bank_size)
        except (QtiExportError, QtiUploadError, RollForwardError, OSError) as exc:
            raise QuizGenError(str(exc)) from exc


def _roll_forward_banks(course, *, bank_size, quiz_ids, dry_run, json_output):
    from QuizGenerator.bank_audit import audit_question_banks
    from QuizGenerator.bank_roll_forward import (
        apply_roll_forward,
        check_journal_path,
        format_roll_forward_plan,
        prepare_roll_forward,
    )

    audit = audit_question_banks(course, minimum_size=bank_size)
    plan = prepare_roll_forward(course, audit, quiz_ids=quiz_ids)
    typer.echo(format_roll_forward_plan(plan))
    if json_output is not None:
        destination = json_output.expanduser()
        check_journal_path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"plan": plan, "status": "dry_run" if dry_run else "planned",
                                           "quizzes": []}, indent=2) + "\n", encoding="utf-8")
    if plan["blocked_reason"]:
        raise QuizGenError(plan["blocked_reason"])
    if dry_run or not plan["eligible"]:
        typer.echo("No Canvas changes made.")
        return
    journal_path = json_output.expanduser() if json_output else Path("out") / (
        "bank-roll-forward-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    )
    typer.echo(f"Recovery journal: {journal_path}")
    quiz_count = len(plan["snapshots"])
    quiz_label = "quiz" if quiz_count == 1 else "quizzes"
    if not typer.confirm(f"Replace {len(plan['eligible'])} groups across {quiz_count} unpublished {quiz_label}?", default=False):
        typer.echo("Cancelled. No Canvas changes made.")
        return
    result = apply_roll_forward(course, plan, journal_path)
    for quiz in result["quizzes"]:
        mappings = ", ".join(f"{old} → {new}" for old, new in quiz["created"].items())
        typer.echo(f"Quiz {quiz['quiz_id']}: {quiz['status']}" + (f" (groups {mappings})" if mappings else ""))
        if quiz["error"]:
            typer.echo(f"  {quiz['error']}")
    typer.echo(f"Recovery journal saved to {journal_path}")
    if result["status"] != "complete":
        raise QuizGenError("Roll-forward stopped. Inspect the recovery journal before retrying; partial changes may require manual review.")


@app.command("practice")
def practice_command(
    tags: list[str] = typer.Argument(..., metavar="TAG", help="Tag filters, e.g. course:cst334 topic:memory."),
    course_id: int = typer.Option(..., "--course-id", help="Canvas course ID."),
    practice_variations: int = typer.Option(
        5, "--practice-variations", min=1, help="Variations per group."
    ),
    practice_question_groups: int = typer.Option(
        5, "--practice-question-groups", min=1, help="Groups per question."
    ),
    practice_points: float = typer.Option(
        1.0, "--practice-points", min=0.0, help="Points per practice question."
    ),
    practice_match: Literal["any", "all"] = typer.Option(
        "any", "--practice-match", help="Tag matching mode: any|all."
    ),
    practice_tag_source: Literal["explicit", "merged", "derived"] = typer.Option(
        "merged",
        "--practice-tag-source",
        help="Tag source: explicit|merged|derived.",
    ),
    practice_assignment_group: str = typer.Option(
        "practice",
        "--practice-assignment-group",
        help="Assignment group name for created quizzes.",
    ),
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
    prod: bool = typer.Option(False, "--prod", help="Use production Canvas environment."),
    delete_assignment_group: bool = typer.Option(
        False,
        "--delete-assignment-group",
        help="Delete existing assignment group before upload.",
    ),
    quiet: bool = typer.Option(False, "--quiet", help="Disable progress bars."),
    allow_generator: bool = typer.Option(
        False,
        "--allow-generator",
        help="Enable FromGenerator questions (executes Python from YAML).",
    ),
    max_backoff_attempts: int | None = typer.Option(
        None, "--max-backoff-attempts", min=1, help="Max attempts for backoff."
    ),
    float_tolerance: float | None = typer.Option(
        None, "--float-tolerance", min=0.0, help="Default float answer tolerance."
    ),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(
            env=env,
            debug=debug,
            allow_generator=allow_generator,
            float_tolerance=float_tolerance,
            max_backoff_attempts=max_backoff_attempts,
        )
        generate_practice_quizzes(
            tag_filters=tags,
            course_id=course_id,
            use_prod=prod,
            env_path=env,
            num_variations=practice_variations,
            question_groups=practice_question_groups,
            points_value=practice_points,
            delete_assignment_group=delete_assignment_group,
            assignment_group_name=practice_assignment_group,
            match_all=(practice_match == "all"),
            tag_source=practice_tag_source,
            quiet=quiet,
            max_backoff_attempts=max_backoff_attempts,
        )

@app.command("import-canvas")
def import_canvas_command(
    course_id: int = typer.Option(..., "--course-id", help="Canvas course ID."),
    quiz_id: int | None = typer.Option(None, "--quiz-id", help="Canvas classic quiz ID."),
    assignment_id: int | None = typer.Option(
        None,
        "--assignment-id",
        help="Canvas assignment ID for a classic quiz.",
    ),
    output: str = typer.Option(
        "out/canvas_import.yaml",
        "--output",
        help="Path for the exported YAML file.",
    ),
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
    prod: bool = typer.Option(False, "--prod", help="Use production Canvas environment."),
    flatten_groups: bool = typer.Option(
        True,
        "--flatten-groups/--preserve-groups",
        help="Flatten Canvas question groups to their first question.",
    ),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(env=env, debug=debug)
        if quiz_id is None and assignment_id is None:
            raise QuizGenError("Provide either --quiz-id or --assignment-id.")
        canvas_interface = CanvasInterface(prod=prod, env_path=env)
        canvas_course = canvas_interface.get_course(course_id=course_id)
        output_path = export_canvas_quiz_to_yaml(
            canvas_course,
            quiz_id=quiz_id,
            assignment_id=assignment_id,
            output_path=output,
            flatten_groups=flatten_groups,
        )
        typer.echo(str(output_path))

@app.command("test")
def test_command(
    num_variations: int = typer.Argument(..., metavar="N", min=1, help="Variations per registered question type."),
    test_questions: list[str] | None = typer.Option(
        None,
        "--test-question",
        "-q",
        help="Only test specific question types. Use multiple times.",
    ),
    strict: bool = typer.Option(False, "--strict", help="Skip Canvas upload if any question type fails."),
    seed: int | None = typer.Option(None, "--seed", help="Base random seed."),
    skip_missing_extras: bool = typer.Option(
        False,
        "--skip-missing-extras",
        help="Skip questions that fail due to missing optional dependencies.",
    ),
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
    prod: bool = typer.Option(False, "--prod", help="Use production Canvas environment."),
    course_id: int | None = typer.Option(None, "--course-id", help="Canvas course ID."),
    latex: bool = typer.Option(False, "--latex", help="Use LaTeX instead of Typst."),
    allow_generator: bool = typer.Option(
        False,
        "--allow-generator",
        help="Enable FromGenerator questions (executes Python from YAML).",
    ),
    embed_images_typst: bool = typer.Option(
        True,
        "--embed-images-typst/--no-embed-images-typst",
        help="Embed images in Typst output.",
    ),
    show_pdf_aids: bool = typer.Option(
        True,
        "--pdf-aids/--no-pdf-aids",
        help="Render optional PDF scaffolding aids.",
    ),
    float_tolerance: float | None = typer.Option(
        None, "--float-tolerance", min=0.0, help="Default float answer tolerance."
    ),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(
            env=env,
            debug=debug,
            allow_generator=allow_generator,
            float_tolerance=float_tolerance,
        )
        use_typst = not latex
        _ensure_dependencies(use_typst=use_typst)
        canvas_course = None
        if course_id:
            canvas_interface = CanvasInterface(prod=prod, env_path=env)
            canvas_course = canvas_interface.get_course(course_id=course_id)
        success = test_all_questions(
            num_variations,
            generate_pdf=True,
            use_typst=use_typst,
            canvas_course=canvas_course,
            strict=strict,
            question_filter=test_questions,
            skip_missing_extras=skip_missing_extras,
            embed_images_typst=embed_images_typst,
            show_pdf_aids=show_pdf_aids,
            seed=seed,
        )
        if not success:
            raise QuizGenError("One or more questions failed during test mode.")

@app.command("deps")
def deps_command(
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
    latex: bool = typer.Option(False, "--latex", help="Use LaTeX checks instead of Typst checks."),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(env=env, debug=debug)
        _ensure_dependencies(use_typst=not latex)
        typer.echo("Dependency check passed.")

@tags_app.command("list")
def tags_list_command(
    tag_source: Literal["explicit", "merged", "derived"] = typer.Option(
        "merged", "--tag-source", help="Tag source: explicit|merged|derived."
    ),
    include_questions: bool = typer.Option(
        False, "--include-questions", help="Include per-question tag lines."
    ),
    only_missing_explicit: bool = typer.Option(
        False,
        "--only-missing-explicit",
        help="Show only question types without explicit tags.",
    ),
    tag_filter: list[str] | None = typer.Option(
        None,
        "--filter",
        help="Optional tag filter. Use multiple times.",
    ),
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(env=env, debug=debug)
        list_registered_tags(
            tag_source=tag_source,
            include_questions=include_questions,
            only_missing_explicit=only_missing_explicit,
            tag_filter=tag_filter,
        )

@tags_app.command("explain")
def tags_explain_command(
    query: str = typer.Argument(..., help="Substring to match against question names."),
    limit: int = typer.Option(20, "--limit", min=1, help="Maximum number of matches to print."),
    env: str = typer.Option(str(Path.home() / ".env"), "--env", help="Path to .env file."),
    debug: bool = typer.Option(False, "--debug", help="Set logging level to debug."),
) -> None:
    with _quizgen_error_boundary():
        _configure_runtime(env=env, debug=debug)
        explain_registered_tags(query, limit=limit)

def main() -> None:
    app()


if __name__ == "__main__":
    main()
