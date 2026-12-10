#!/usr/bin/env python
import copy
import importlib
import importlib.metadata
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import yaml
from lms_interface.canvas_interface import CanvasInterface

if __package__ in {None, ""}:
  # Prefer the repository checkout when this file is executed directly.
  # This keeps local development and the installed `quizgen` package from
  # drifting apart when the repo has changes that are not yet installed.
  _REPO_ROOT = Path(__file__).resolve().parents[1]
  if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

  _question_module = importlib.import_module("QuizGenerator.generation.question")
  _quiz_module = importlib.import_module("QuizGenerator.generation.quiz")
  _review_html_module = importlib.import_module("QuizGenerator.generation.review_html")
  _iframe_export_module = importlib.import_module("QuizGenerator.generation.iframe_export")
else:
  _question_module = importlib.import_module(".generation.question", package=__package__)
  _quiz_module = importlib.import_module(".generation.quiz", package=__package__)
  _review_html_module = importlib.import_module(".generation.review_html", package=__package__)
  _iframe_export_module = importlib.import_module(".generation.iframe_export", package=__package__)

Question = _question_module.Question
QuestionGroup = _question_module.QuestionGroup
QuestionRegistry = _question_module.QuestionRegistry
Quiz = _quiz_module.Quiz
render_review_html_document = _review_html_module.render_review_html_document
export_iframe_variants = _iframe_export_module.export_iframe_variants

log = logging.getLogger(__name__)


class QuizGenError(Exception):
  """User-facing error for CLI operations."""


def _get_cli_version() -> str:
  try:
    return importlib.metadata.version("QuizGenerator")
  except importlib.metadata.PackageNotFoundError:
    return "unknown"


def _check_dependencies(*, require_typst: bool, require_latex: bool) -> tuple[bool, list[str]]:
  missing = []

  if require_typst and shutil.which("typst") is None:
    missing.append("Typst not found. Install from https://typst.app/ or ensure `typst` is in PATH.")

  if require_latex and shutil.which("latexmk") is None:
    missing.append("latexmk not found. Install a LaTeX distribution that provides latexmk.")

  # Pandoc is optional but improves markdown rendering.
  if shutil.which("pandoc") is None:
    log.warning("Pandoc not found. Markdown rendering may be lower quality.")

  return (len(missing) == 0), missing


def test_all_questions(
    num_variations: int,
    generate_pdf: bool = False,
    use_typst: bool = True,
    canvas_course=None,
    strict: bool = False,
    question_filter: list = None,
    skip_missing_extras: bool = False,
    embed_images_typst: bool = False,
    show_pdf_aids: bool = True,
    seed: int | None = None,
):
  """
  Test all registered questions by generating N variations of each.

  This helps verify that all question types work correctly and can generate
  valid output without errors.

  Args:
    num_variations: Number of variations to generate for each question type
    generate_pdf: If True, generate a PDF with all successful questions
    use_typst: If True, use Typst for PDF generation; otherwise use LaTeX
    canvas_course: If provided, push a test quiz to this Canvas course
    strict: If True, skip PDF/Canvas generation if any questions fail
    question_filter: If provided, only test questions whose names contain one of these strings (case-insensitive)
    seed: Base seed for deterministic runs; if None, a fresh seed is generated each run
  """
  # Allow FromGenerator during test_all runs so coverage includes generator-based questions.
  os.environ["QUIZGEN_ALLOW_GENERATOR"] = "1"
  # Ensure all premade questions are loaded
  QuestionRegistry.load_premade_questions()

  registered_questions = QuestionRegistry._registry

  # Filter questions if a filter list is provided
  if question_filter:
    filter_lower = [f.lower() for f in question_filter]
    registered_questions = {
      name: cls for name, cls in registered_questions.items()
      if any(f in name.lower() for f in filter_lower)
    }
    if not registered_questions:
      print(f"No questions matched filter: {question_filter}")
      print(f"Available questions: {sorted(QuestionRegistry._registry.keys())}")
      return False
    print(f"Filtered to {len(registered_questions)} questions matching: {question_filter}")

  total_questions = len(registered_questions)

  # Test defaults for questions that require external input
  # These are "template" questions that can't work without content
  TEST_DEFAULTS = {
    'fromtext': {'text': 'Test question placeholder text.'},
    'fromgenerator': {'generator': 'return "Generated test content"'},
  }

  run_seed = seed if seed is not None else random.SystemRandom().randint(0, 2**31 - 1)
  seed_rng = random.Random(run_seed)
  if seed is None:
    print(f"Test run seed: {run_seed} (auto-generated; pass --seed {run_seed} to reproduce)")
  else:
    print(f"Test run seed: {run_seed}")

  print(f"\nTesting {total_questions} registered question types with {num_variations} variations each...")
  print("=" * 70)

  failed_questions = []
  skipped_questions = []
  successful_questions = []
  # Collect question instances for PDF/Canvas generation
  test_question_instances = []

  for i, (question_name, question_class) in enumerate(sorted(registered_questions.items()), 1):
    print(f"\n[{i}/{total_questions}] Testing: {question_name}")
    print(f"  Class: {question_class.__name__}")

    question_failures = []

    for variation in range(num_variations):
      variation_seed = seed_rng.randint(0, 2**31 - 1)
      try:
        # Get any test defaults for this question type
        extra_kwargs = TEST_DEFAULTS.get(question_name, {})

        # Create question instance with minimal required params
        question = question_class(
          name=f"{question_name} (v{variation+1})",
          points_value=1.0,
          **extra_kwargs
        )

        # Generate the question (this calls refresh and builds the AST)
        instance = question.instantiate(rng_seed=variation_seed, max_backoff_attempts=200)
        question_ast = question._build_question_ast(instance)

        # Try rendering to both formats to catch format-specific issues
        try:
          question_ast.render("html")
        except Exception as e:
          tb = traceback.format_exc()
          question_failures.append(f"  Variation {variation+1}: HTML render failed - {e}\n{tb}")
          continue

        try:
          question_ast.render("typst", show_pdf_aids=show_pdf_aids)
        except Exception as e:
          tb = traceback.format_exc()
          question_failures.append(f"  Variation {variation+1}: Typst render failed - {e}\n{tb}")
          continue

        # If we got here, the question works - save the instance
        test_question_instances.append(question)

      except ImportError as e:
        if skip_missing_extras:
          skipped_questions.append(question_name)
          log.warning(f"Skipping {question_name} due to missing optional dependency: {e}")
          question_failures = []
          break
        tb = traceback.format_exc()
        question_failures.append(f"  Variation {variation+1}: Generation failed - {e}\n{tb}")
      except Exception as e:
        tb = traceback.format_exc()
        question_failures.append(f"  Variation {variation+1}: Generation failed - {e}\n{tb}")

    if question_failures:
      print(f"  FAILED ({len(question_failures)}/{num_variations} variations)")
      for failure in question_failures:
        print(failure)
      failed_questions.append((question_name, question_failures))
    elif question_name in skipped_questions:
      print("  SKIPPED (missing optional dependency)")
    else:
      print(f"  OK ({num_variations}/{num_variations} variations)")
      successful_questions.append(question_name)

  # Summary
  print("\n" + "=" * 70)
  print("TEST SUMMARY")
  print("=" * 70)
  print(f"Total question types: {total_questions}")
  print(f"Successful: {len(successful_questions)}")
  print(f"Failed: {len(failed_questions)}")
  if skipped_questions:
    print(f"Skipped (missing extras): {len(set(skipped_questions))}")

  if failed_questions:
    print("\nFailed questions:")
    for name, failures in failed_questions:
      print(f"  - {name}: {len(failures)} failures")
  if skipped_questions:
    print("\nSkipped questions (missing extras):")
    for name in sorted(set(skipped_questions)):
      print(f"  - {name}")

  print("=" * 70)

  # Generate PDF and/or push to Canvas if requested
  if strict and failed_questions:
    print("\n[STRICT MODE] Skipping PDF/Canvas generation due to failures")
  elif (generate_pdf or canvas_course) and test_question_instances:
    print(f"\nCreating test quiz with {len(test_question_instances)} questions...")

    # Create a Quiz object with all successful questions
    test_quiz = Quiz(
      name="Test All Questions",
      questions=test_question_instances,
      practice=True
    )

    if generate_pdf:
      print("Generating PDF...")
      pdf_seed = seed_rng.randint(0, 2**31 - 1)
      print(f"PDF example seed: {pdf_seed}")
      if use_typst:
        typst_text = test_quiz.get_quiz(rng_seed=pdf_seed).render(
          "typst",
          embed_images_typst=embed_images_typst,
          show_pdf_aids=show_pdf_aids
        )
        if not generate_typst(typst_text, remove_previous=True, name_prefix="test_all_questions"):
          log.error("Test PDF generation failed (Typst).")
          return False
      else:
        latex_text = test_quiz.get_quiz(rng_seed=pdf_seed).render_latex()
        if not generate_latex(latex_text, remove_previous=True, name_prefix="test_all_questions"):
          log.error("Test PDF generation failed (LaTeX).")
          return False
      print("PDF generated in out/ directory")

    if canvas_course:
      print("Pushing to Canvas...")
      quiz_title = f"Test All Questions ({int(datetime.now().timestamp())} : {datetime.now().strftime('%b %d %I:%M%p')})"
      upload_quiz_to_canvas(
        canvas_course,
        test_quiz,
        1,
        title=quiz_title,
        is_practice=True
      )
      print(f"Quiz '{quiz_title}' pushed to Canvas")

  return len(failed_questions) == 0


def _practice_question_defaults(registered_name: str) -> dict:
  defaults = {
    "fromtext": {"text": "Practice placeholder question."},
    "fromgenerator": {"generator": "return 'Practice placeholder question.'"},
    "fromyaml": {"yaml_spec": {"body": ["Practice placeholder question."], "explanation": []}},
  }
  return defaults.get(registered_name.lower(), {})


def _tags_match(candidate_tags: set[str], requested_tags: set[str], *, match_all: bool) -> bool:
  if not requested_tags:
    return True
  if match_all:
    return requested_tags.issubset(candidate_tags)
  return bool(candidate_tags & requested_tags)


def _build_practice_question(registered_name: str, question_cls, *, points_value: float):
  pretty_name = question_cls.__name__.replace("Question", "") or question_cls.__name__
  try:
    question = QuestionRegistry.create(
      registered_name,
      name=pretty_name,
      points_value=points_value,
      **_practice_question_defaults(registered_name)
    )
    return question, None
  except Exception as exc:
    return None, str(exc)


def _question_tags_for_source(question, tag_source: str) -> set[str]:
  if tag_source == "explicit":
    return set(getattr(question, "explicit_tags", set()))
  if tag_source == "derived":
    return set(getattr(question, "derived_tags", set()))
  return set(getattr(question, "tags", set()))


def generate_practice_quizzes(
    *,
    tag_filters: list[str],
    course_id: int,
    use_prod: bool = False,
    env_path: str | None = None,
    num_variations: int = 5,
    question_groups: int = 1,
    points_value: float = 1.0,
    delete_assignment_group: bool = False,
    assignment_group_name: str = "practice",
    match_all: bool = False,
    tag_source: str = "merged",
    quiet: bool = False,
    max_backoff_attempts=None
):
  requested_tags = Question.normalize_tags(tag_filters)
  if not requested_tags:
    raise QuizGenError("No valid tags supplied for practice generation.")

  QuestionRegistry.load_premade_questions()
  selected: list[tuple[str, object, set[str]]] = []
  skipped: list[tuple[str, str]] = []
  available_tags: set[str] = set()

  for registered_name, question_cls in sorted(QuestionRegistry._registry.items()):
    question, error = _build_practice_question(
      registered_name,
      question_cls,
      points_value=points_value
    )
    if question is None:
      skipped.append((registered_name, error or "unknown error"))
      continue

    question_tags = _question_tags_for_source(question, tag_source)
    available_tags.update(question_tags)
    if _tags_match(question_tags, requested_tags, match_all=match_all):
      selected.append((registered_name, question, question_tags))

  if not selected:
    available = ", ".join(sorted(available_tags)) if available_tags else "<none>"
    match_mode = "all" if match_all else "any"
    raise QuizGenError(
      f"No practice questions matched tags {sorted(requested_tags)} with match mode '{match_mode}' "
      f"using tag source '{tag_source}'. "
      f"Available tags: {available}"
    )

  canvas_interface = CanvasInterface(prod=use_prod, env_path=env_path)
  canvas_course = canvas_interface.get_course(course_id=course_id)
  assignment_group = canvas_course.create_assignment_group(
    name=assignment_group_name,
    delete_existing=delete_assignment_group
  )

  selected.sort(key=lambda item: item[1].name.lower())
  for registered_name, question, question_tags in selected:
    title = f"(Practice) {question.name}"
    tag_text = ", ".join(sorted(question_tags))
    repeated_questions = [question]
    for _ in range(max(0, question_groups - 1)):
      clone, error = _build_practice_question(
        registered_name,
        question.__class__,
        points_value=points_value
      )
      if clone is None:
        raise QuizGenError(
          f"Failed to create repeated practice question for '{registered_name}': {error}"
        )
      repeated_questions.append(clone)

    quiz = Quiz(
      name=title,
      questions=repeated_questions,
      practice=False,
      description=(
        f"Auto-generated practice quiz for '{registered_name}'. "
        f"Tags: {tag_text}. "
        f"{question_groups} question group(s), {num_variations} variation(s) per group."
      )
    )
    upload_quiz_to_canvas(
      canvas_course,
      quiz,
      num_variations,
      title=title,
      is_practice=False,
      assignment_group=assignment_group,
      max_backoff_attempts=max_backoff_attempts,
      quiet=quiet
    )

  if skipped:
    log.info(
      f"Skipped {len(skipped)} question type(s) that could not be instantiated for practice generation."
    )
    for name, reason in skipped[:10]:
      log.info(f"  - {name}: {reason}")
    if len(skipped) > 10:
      log.info(f"  ... and {len(skipped) - 10} more.")

  log.info(
    f"Generated {len(selected)} practice quizzes matching tags {sorted(requested_tags)} "
    f"({'all' if match_all else 'any'} mode, tag source='{tag_source}')."
  )


def _collect_registered_question_tag_rows(*, points_value: float = 1.0):
  QuestionRegistry.load_premade_questions()
  rows = []
  skipped: list[tuple[str, str, str]] = []
  for registered_name, question_cls in sorted(QuestionRegistry._registry.items()):
    question, error = _build_practice_question(
      registered_name,
      question_cls,
      points_value=points_value
    )
    if question is None:
      skipped.append((registered_name, question_cls.__name__, error or "unknown error"))
      continue
    rows.append({
      "registered_name": registered_name,
      "class_name": question_cls.__name__,
      "explicit_tags": set(getattr(question, "explicit_tags", set())),
      "derived_tags": set(getattr(question, "derived_tags", set())),
      "merged_tags": set(getattr(question, "tags", set())),
    })
  return rows, skipped


def _row_tags_for_source(row: dict, tag_source: str) -> set[str]:
  if tag_source == "explicit":
    return set(row.get("explicit_tags", set()))
  if tag_source == "derived":
    return set(row.get("derived_tags", set()))
  return set(row.get("merged_tags", set()))


def list_registered_tags(
    *,
    tag_source: str = "merged",
    include_questions: bool = False,
    only_missing_explicit: bool = False,
    tag_filter: list[str] | None = None,
):
  rows, skipped = _collect_registered_question_tag_rows()
  analyzed_total = len(rows)
  explicit_coverage = sum(1 for row in rows if row.get("explicit_tags"))

  if only_missing_explicit:
    rows = [row for row in rows if not row.get("explicit_tags")]

  normalized_filter = Question.normalize_tags(tag_filter) if tag_filter else set()
  if normalized_filter:
    rows = [
      row for row in rows
      if _row_tags_for_source(row, tag_source) & normalized_filter
    ]

  print(f"Analyzed question types: {analyzed_total}")
  print(f"Explicit tag coverage: {explicit_coverage}/{analyzed_total}")
  print(f"Skipped (could not instantiate): {len(skipped)}")
  print(f"View tag source: {tag_source}")
  if normalized_filter:
    print(f"Filter: {', '.join(sorted(normalized_filter))}")

  if not rows:
    print("No question types matched the current tag query.")
    return

  from collections import Counter
  tag_counter = Counter()
  for row in rows:
    for tag in sorted(_row_tags_for_source(row, tag_source)):
      tag_counter[tag] += 1

  print(f"Matching question types: {len(rows)}")
  print("Tags:")
  for tag, count in sorted(tag_counter.items(), key=lambda item: (-item[1], item[0])):
    print(f"  {tag}: {count}")

  if only_missing_explicit or include_questions:
    print("Questions:")
    for row in sorted(rows, key=lambda item: item["registered_name"]):
      tags_text = ", ".join(sorted(_row_tags_for_source(row, tag_source))) or "--"
      print(f"  {row['registered_name']} ({row['class_name']}): {tags_text}")

  if skipped:
    print("Skipped question types:")
    for name, class_name, reason in skipped[:20]:
      print(f"  {name} ({class_name}): {reason}")
    if len(skipped) > 20:
      print(f"  ... and {len(skipped) - 20} more")


def explain_registered_tags(query: str, *, limit: int = 20):
  rows, skipped = _collect_registered_question_tag_rows()
  query_lower = query.strip().lower()
  if not query_lower:
    raise QuizGenError("Query for `tags explain` cannot be empty.")

  matches = [
    row for row in rows
    if query_lower in row["registered_name"].lower() or query_lower in row["class_name"].lower()
  ]
  if not matches:
    raise QuizGenError(f"No question types matched query '{query}'.")

  print(f"Matches: {len(matches)}")
  for row in sorted(matches, key=lambda item: item["registered_name"])[:limit]:
    explicit = ", ".join(sorted(row["explicit_tags"])) or "--"
    derived = ", ".join(sorted(row["derived_tags"])) or "--"
    merged = ", ".join(sorted(row["merged_tags"])) or "--"
    print(f"{row['registered_name']} ({row['class_name']})")
    print(f"  explicit: {explicit}")
    print(f"  derived : {derived}")
    print(f"  merged  : {merged}")

  if len(matches) > limit:
    print(f"... {len(matches) - limit} additional match(es) omitted (use --limit to increase).")

  if skipped:
    print(f"Skipped question types during analysis: {len(skipped)}")


def generate_latex(latex_text, remove_previous=False, name_prefix=None) -> bool:
  """
  Generate PDF from LaTeX source code.

  Args:
    latex_text: The LaTeX source code to compile
    remove_previous: Whether to remove the 'out' directory before generating
    name_prefix: Optional prefix for the temporary filename (e.g., quiz name)
  """
  if remove_previous:
    if os.path.exists('out'): shutil.rmtree('out')

  prefix = f"{sanitize_filename(name_prefix)}-" if name_prefix else "tmp"
  tmp_tex = tempfile.NamedTemporaryFile('w', prefix=prefix)

  tmp_tex.write(latex_text)

  tmp_tex.flush()
  os.makedirs(os.path.join("out", "debug"), exist_ok=True)
  debug_name = f"debug-{datetime.now().strftime('%Y%m%d-%H%M%S')}.tex"
  shutil.copy(f"{tmp_tex.name}", os.path.join("out", "debug", debug_name))
  try:
    result = subprocess.run(
      f"latexmk -pdf -shell-escape -output-directory={os.path.join(os.getcwd(), 'out')} {tmp_tex.name}",
      shell=True,
      capture_output=True,
      timeout=30,
      check=False
    )
  except subprocess.TimeoutExpired:
    logging.error("Latex Compile timed out")
    tmp_tex.close()
    return False

  cleanup_result = subprocess.run(
    f"latexmk -c {tmp_tex.name} -output-directory={os.path.join(os.getcwd(), 'out')}",
    shell=True,
    capture_output=True,
    timeout=30,
    check=False
  )
  tmp_tex.close()
  if result.returncode != 0:
    stderr_text = result.stderr.decode("utf-8", errors="ignore")
    log.error(f"Latex compilation failed: {stderr_text}")
    return False
  if cleanup_result.returncode != 0:
    stderr_text = cleanup_result.stderr.decode("utf-8", errors="ignore")
    log.warning(f"Latex cleanup failed: {stderr_text}")
  return True


def sanitize_filename(name):
  """
  Sanitize a quiz name for use as a filename prefix.

  Converts spaces to underscores, removes special characters,
  and limits length to avoid overly long filenames.

  Example: "CST 334 Exam 4 (Fall 25)" -> "CST_334_Exam_4_Fall_25"
  """
  # Replace spaces with underscores
  sanitized = name.replace(' ', '_')

  # Remove characters that aren't alphanumeric, underscore, or hyphen
  sanitized = re.sub(r'[^\w\-]', '', sanitized)

  # Limit length to avoid overly long filenames (keep first 50 chars)
  if len(sanitized) > 50:
    sanitized = sanitized[:50]

  return sanitized


def _generate_short_id(length: int = 12) -> str:
  return uuid.uuid4().hex[:length]


def _iter_question_entries(exam_dict: dict):
  questions = exam_dict.get("questions")
  if isinstance(questions, list):
    for entry in questions:
      if isinstance(entry, dict):
        yield entry
    return
  if not isinstance(questions, dict):
    return
  for question_definitions in questions.values():
    if not isinstance(question_definitions, dict):
      continue
    for q_name, q_data in question_definitions.items():
      if q_name == "_config":
        continue
      if not isinstance(q_data, dict):
        continue
      group_config = q_data.get("_config", {}) or {}
      if group_config.get("group", False):
        for group_name, group_data in q_data.items():
          if group_name == "_config":
            continue
          if isinstance(group_data, dict):
            yield group_data
      else:
        yield q_data


def _annotate_exam_dicts_for_replay(exam_dicts: list[dict]) -> None:
  for exam_dict in exam_dicts:
    if not isinstance(exam_dict, dict):
      continue
    if not exam_dict.get("yaml_id"):
      exam_dict["yaml_id"] = _generate_short_id(8)

    seen_ids: set[str] = set()
    for entry in _iter_question_entries(exam_dict):
      existing = entry.get("question_id")
      if existing:
        entry["question_id"] = str(existing)
        seen_ids.add(entry["question_id"])

    for entry in _iter_question_entries(exam_dict):
      if entry.get("question_id"):
        continue
      new_id = _generate_short_id(12)
      while new_id in seen_ids:
        new_id = _generate_short_id(12)
      entry["question_id"] = new_id
      seen_ids.add(new_id)


def _replay_yaml_path(path_to_quiz_yaml: str) -> str:
  base = os.path.splitext(os.path.basename(path_to_quiz_yaml))[0]
  sanitized = sanitize_filename(base) or "quiz"
  return os.path.join("out", f"{sanitized}_replay.yaml")


def _log_replay_yaml_notification(replay_path: str, *, sample_num_outputs: int) -> None:
  log.info(f"Wrote replay YAML to {replay_path}")
  log.info(
    "Replay YAML preserves question_id values for QR regeneration. "
    f"Reuse it with the same output count, e.g. --num-pdfs {sample_num_outputs} or --num-htmls {sample_num_outputs}."
  )
  log.info(
    f"Regenerate scanned QR answers with: quizregen --image <scan-image> --yaml {replay_path}"
  )


def _collect_recent_pdfs(start_time: float, *, out_dir: str = "out") -> list[str]:
  if not os.path.isdir(out_dir):
    return []
  pdfs: list[str] = []
  for name in os.listdir(out_dir):
    if not name.lower().endswith(".pdf"):
      continue
    path = os.path.join(out_dir, name)
    try:
      if os.path.getmtime(path) >= start_time - 1:
        pdfs.append(path)
    except OSError:
      continue
  return sorted(pdfs)


def _bundle_outputs(
  replay_path: str | None,
  *,
  bundle_label: str,
  pdf_paths: list[str] | None = None,
  html_paths: list[str] | None = None,
) -> str | None:
  out_dir = "out"
  if not os.path.isdir(out_dir):
    return None
  bundle_name = f"{sanitize_filename(bundle_label)}_bundle.zip"
  bundle_path = os.path.join(out_dir, bundle_name)
  pdfs = pdf_paths or []
  htmls = html_paths or []
  if not pdfs and not htmls and not replay_path:
    return None
  with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for pdf_path in pdfs:
      if os.path.exists(pdf_path):
        bundle.write(pdf_path, arcname=os.path.basename(pdf_path))
    for html_path in htmls:
      if os.path.exists(html_path):
        bundle.write(html_path, arcname=os.path.basename(html_path))
    if replay_path and os.path.exists(replay_path):
      bundle.write(replay_path, arcname=os.path.basename(replay_path))
  return bundle_path


def _canvas_payload_fingerprint(payload):
  fingerprint = _normalize_canvas_html(payload.get("question_text", ""))
  answers = payload.get("answers", [])
  try:
    fingerprint += "".join(
      "|".join(
        f"{k}:{a[k]}"
        for k in sorted(a.keys())
        if k != "blank_id"
      )
      for a in answers
    )
  except TypeError:
    log.warning("Failed to fingerprint Canvas answers; falling back to question text only.")
  return fingerprint


def _normalize_canvas_html(html: str) -> str:
  """
  Normalize HTML for Canvas dedupe.

  Strips volatile URLs (e.g., uploaded image file IDs) while preserving
  stable attributes like data-quizgen-hash for image identity.
  """
  if not html:
    return ""
  # Only strip src on <img> tags that include data-quizgen-hash.
  def _normalize_img_tag(match: re.Match) -> str:
    tag = match.group(0)
    if "data-quizgen-hash" not in tag:
      return tag
    return re.sub(r'\s+src=(".*?"|\'.*?\')', r' src="__URL__"', tag)

  normalized = re.sub(r"<img\b[^>]*>", _normalize_img_tag, html)
  # Collapse whitespace for stability across rendering differences.
  normalized = re.sub(r"\s+", " ", normalized).strip()
  return normalized


def _build_canvas_payloads(
    question,
    course,
    canvas_quiz,
    num_variations,
    seed_base,
    max_attempts=1000,
    max_backoff_attempts=None,
    show_progress_bar: bool = False,
    progress_label: str | None = None,
    generation_callback=None
):
  max_variations = num_variations
  possible_variations = getattr(question, "possible_variations", None)
  try:
    if possible_variations is not None:
      max_variations = min(max_variations, int(possible_variations))
  except Exception:
    pass

  payloads = []
  seen = set()
  progress = None
  if show_progress_bar:
    try:
      from tqdm import tqdm
    except Exception as exc:
      log.warning(f"Progress bar requested but tqdm is unavailable: {exc}")
    else:
      desc = progress_label or f"Preparing {question.name}"
      progress = tqdm(total=max_variations, desc=desc, unit="var", leave=True)
  for attempt in range(max_attempts):
    rng_seed = seed_base + (attempt * 1000)
    payload = question.get__canvas(
      course,
      canvas_quiz,
      rng_seed=rng_seed,
      max_backoff_attempts=max_backoff_attempts
    )
    fingerprint = _canvas_payload_fingerprint(payload)
    if fingerprint in seen:
      continue
    seen.add(fingerprint)
    payloads.append(payload)
    if generation_callback is not None:
      generation_callback({"event": "success"})
    if progress is not None:
      progress.update(1)
    if len(payloads) >= max_variations:
      break
  if generation_callback is not None:
    generation_callback({
      "event": "complete",
      "generated": len(payloads),
      "expected": max_variations
    })
  if progress is not None:
    progress.close()

  if len(payloads) < max_variations:
    log.warning(
      f"Completed question '{question.name}': {len(payloads)}/{max_variations} variations "
      f"after {max_attempts} attempts (dedup collisions or limited variation space)."
    )
  return payloads


def upload_quiz_to_canvas(
    canvas_course,
    quiz,
    num_variations,
    *,
    title=None,
    is_practice=False,
    assignment_group=None,
    optimize_layout=False,
    max_backoff_attempts=None,
    quiet: bool = False,
    canvas_upload_workers: int | None = None,
    question_banks=None,
):
  ordered_questions = quiz.get_ordered_questions(optimize_layout=optimize_layout)
  # Complete and verify imports before creating a quiz that references them.
  bank_ids = {}
  if question_banks is not None:
    for question in ordered_questions:
      bank_ids[id(question)] = question_banks.ensure(question)
  if assignment_group is None:
    assignment_group = canvas_course.create_assignment_group()

  canvas_quiz = canvas_course.add_quiz(
    assignment_group,
    title,
    is_practice=is_practice,
    description=quiz.description
  )

  total_questions = len(ordered_questions)
  log.info(f"Starting to push quiz '{title or canvas_quiz.title}' with {total_questions} questions to Canvas")
  log.info(f"Target: {num_variations} variations per question")
  show_progress_bar = not quiet
  create_question_kwargs = {}
  if canvas_upload_workers is not None:
    create_question_kwargs["max_workers"] = canvas_upload_workers
    log.info("Using %d concurrent Canvas upload worker(s).", canvas_upload_workers)
  overall_bar = None
  if show_progress_bar:
    try:
      from tqdm import tqdm
    except Exception as exc:
      log.warning(f"Progress bar requested but tqdm is unavailable: {exc}")
    else:
      overall_total_expected = 0
      for question_i, question in enumerate(ordered_questions):
        seed_base = question_i * 100_000
        if isinstance(question, QuestionGroup):
          if question.pick_once:
            selected = question._select_questions(seed_base)
          else:
            selected = list(question.questions)
          expected = num_variations * len(selected)
        else:
          expected = num_variations
        overall_total_expected += expected * 2

      overall_bar = tqdm(
        total=overall_total_expected,
        desc="Overall (gen+upload)",
        unit="var",
        leave=True
      )

  def make_overall_callback(expected_total: int):
    if overall_bar is None:
      return None
    completed_local = 0

    def _callback(event):
      nonlocal completed_local
      event_type = event.get("event")
      if event_type in {"success", "failed"}:
        overall_bar.update(1)
        completed_local += 1
      if event_type == "complete":
        expected = event.get("expected", expected_total)
        if expected > completed_local:
          overall_bar.update(expected - completed_local)
          completed_local = expected

    return _callback

  for question_i, question in enumerate(ordered_questions):
    label = f"[{question_i + 1}/{total_questions}] {question.name}"
    log.info(f"Preparing question {label}")
    seed_base = question_i * 100_000

    bank_id = bank_ids.get(id(question))
    if bank_id is not None:
      canvas_quiz.create_question_group([{
        "name": question.name,
        "pick_count": 1,
        "question_points": question.points_value,
        "assessment_question_bank_id": bank_id,
      }])
      if overall_bar is not None:
        overall_bar.update(num_variations * 2)
      continue

    if isinstance(question, QuestionGroup):
      if question.pick_once:
        selected = question._select_questions(seed_base)
      else:
        selected = list(question.questions)

      expected = num_variations * len(selected)
      generation_callback = make_overall_callback(expected)
      upload_callback = make_overall_callback(expected)

      group_payloads = []
      for idx, sub_question in enumerate(selected):
        sub_seed_base = seed_base + (idx * 10_000)
        group_payloads.extend(_build_canvas_payloads(
            sub_question,
            canvas_course.course,
            canvas_quiz,
            num_variations,
            sub_seed_base,
            max_backoff_attempts=max_backoff_attempts,
            show_progress_bar=show_progress_bar,
            progress_label=f"Preparing {label}",
            generation_callback=generation_callback
        ))

      log.info(f"Uploading group {label} with {len(group_payloads)} variations")
      canvas_course.create_question(
        canvas_quiz,
        group_payloads,
        group_name=question.name,
        question_points=question.points_value,
        pick_count=question.num_to_pick,
        show_progress_bar=show_progress_bar,
        progress_label=f"Uploading {label}",
        progress_callback=upload_callback,
        **create_question_kwargs,
      )
      continue

    expected = num_variations
    generation_callback = make_overall_callback(expected)
    upload_callback = make_overall_callback(expected)

    payloads = _build_canvas_payloads(
      question,
      canvas_course.course,
      canvas_quiz,
      num_variations,
      seed_base,
      max_backoff_attempts=max_backoff_attempts,
      show_progress_bar=show_progress_bar,
      progress_label=f"Preparing {label}",
      generation_callback=generation_callback
    )
    log.info(f"Uploading question {label} with {len(payloads)} variations")
    canvas_course.create_question(
      canvas_quiz,
      payloads,
      group_name=question.name,
      question_points=question.points_value,
      pick_count=1,
      show_progress_bar=show_progress_bar,
      progress_label=f"Uploading {label}",
      progress_callback=upload_callback,
      **create_question_kwargs,
    )

  if overall_bar is not None:
    overall_bar.close()
  log.info(f"Canvas quiz URL: {canvas_quiz.html_url}")
  return canvas_quiz


def generate_typst(typst_text, remove_previous=False, name_prefix=None, *, layout_output=None) -> bool:
  """
  Generate PDF from Typst source code.

  Similar to generate_latex, but uses typst compiler instead of latexmk.

  Args:
    typst_text: The Typst source code to compile
    remove_previous: Whether to remove the 'out' directory before generating
    name_prefix: Optional prefix for the temporary filename (e.g., quiz name)
    layout_output: Optional dictionary populated with final scan geometry and PDF filename
  """
  if remove_previous:
    if os.path.exists('out'):
      shutil.rmtree('out')

  # Ensure output directory exists
  os.makedirs('out', exist_ok=True)

  # Keep Typst source under the workspace instead of the system temp directory.
  # Sandboxed Typst installations (notably the Ubuntu Snap package) cannot
  # necessarily read host /tmp, while they can access the working tree.
  prefix = f"{sanitize_filename(name_prefix)}-" if name_prefix else "tmp"
  output_dir = os.path.abspath('out')
  with tempfile.TemporaryDirectory(dir=output_dir, prefix="typst-tmp-") as temp_dir:
    with tempfile.NamedTemporaryFile(
      'w', suffix='.typ', delete=False, prefix=prefix, dir=temp_dir
    ) as tmp_typ:
      tmp_typ.write(typst_text)
      temp_typ_path = tmp_typ.name

    # Save debug copy
    os.makedirs(os.path.join("out", "debug"), exist_ok=True)
    debug_name = f"debug-{datetime.now().strftime('%Y%m%d-%H%M%S')}.typ"
    shutil.copy(temp_typ_path, os.path.join("out", "debug", debug_name))

    # Query performs layout and allocation assertions before writing a PDF.
    if layout_output is not None or re.search(r"questions_per_page:\s*[0-9]+", typst_text):
      try:
        preflight = subprocess.run(
          ['typst', 'eval', 'query(<scan-layout>)', '--root', '/', '--in', temp_typ_path],
          capture_output=True, text=True, timeout=30,
        )
      except subprocess.TimeoutExpired:
        log.error("Typst allocation preflight timed out")
        return False
      if preflight.returncode:
        log.error("Typst allocation preflight failed: %s", preflight.stderr)
        return False

      if layout_output is not None:
        from QuizGenerator.generation.scan_layout import collect_scan_layout
        layout_output.update(collect_scan_layout(json.loads(preflight.stdout)))

    # Compile with typst
    output_pdf = os.path.join(os.getcwd(), 'out', os.path.basename(temp_typ_path).replace('.typ', '.pdf'))
    
    # Use --root to set the filesystem root so absolute paths work correctly
    p = subprocess.Popen(
      ['typst', 'compile', '--root', '/', temp_typ_path, output_pdf],
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE
    )

    try:
      stdout, stderr = p.communicate(timeout=30)
      if p.returncode != 0:
        stderr_text = stderr.decode("utf-8", errors="ignore")
        log.error(f"Typst compilation failed: {stderr_text}")
        return False
    except subprocess.TimeoutExpired:
      log.error("Typst compile timed out")
      p.kill()
      p.communicate()
      return False
    if layout_output is not None:
      layout_output["pdf"] = os.path.basename(output_pdf)
  return True


def generate_review_html(html_text: str, *, output_name: str, remove_previous: bool = False) -> str:
  """Write a standalone review HTML file to out/ and return its path."""
  if remove_previous and os.path.exists("out"):
    shutil.rmtree("out")

  os.makedirs("out", exist_ok=True)
  output_path = os.path.join("out", f"{output_name}.html")
  with open(output_path, "w", encoding="utf-8") as handle:
    handle.write(html_text)
  return output_path


def generate_quiz(
    path_to_quiz_yaml,
    num_pdfs=0,
    num_htmls=0,
    num_canvas=0,
    use_prod=False,
    course_id=None,
    delete_assignment_group=False,
    use_typst=False,
    use_typst_measurement=False,
    base_seed=None,
    env_path=None,
    consistent_pages=False,
    layout_samples=10,
    layout_safety_factor=1.1,
    embed_images_typst=True,
    show_pdf_aids=True,
    optimize_layout=False,
    max_backoff_attempts=None,
    quiet: bool = False,
    iframe_variations: int = 0,
    iframe_output_dir: str | None = None,
    qti_variations: int = 0,
    qti_upload: bool = False,
    qti_group_variations: bool = False,
    qti_pick_count: int = 1,
    date_stamp: bool = False,
    body_length: int | None = None,
    explanation_length: int | None = None,
    canvas_suppress_parts: set[str] | None = None,
    canvas_upload_workers: int | None = None,
    canvas_banks: bool = False,
    bank_size: int = 100,
):

  start_time = time.time()
  if canvas_banks and num_canvas < 1:
    raise QuizGenError("--canvas-banks requires --num-canvas at least 1; use quizgen banks to prepare banks alone.")
  if qti_group_variations and qti_variations < 1:
    raise QuizGenError("--qti-group-variations requires --qti-variations at least 1.")
  if qti_pick_count < 1:
    raise QuizGenError("--qti-pick-count must be at least 1.")
  if qti_pick_count != 1 and not qti_group_variations:
    raise QuizGenError("--qti-pick-count requires --qti-group-variations.")
  if qti_group_variations and qti_pick_count > qti_variations:
    raise QuizGenError("--qti-pick-count cannot exceed --qti-variations.")
  with open(path_to_quiz_yaml) as fid:
    raw_exam_dicts = list(yaml.safe_load_all(fid))

  replay_exam_dicts = None
  if num_pdfs > 0 or num_htmls > 0:
    replay_exam_dicts = copy.deepcopy(raw_exam_dicts)
    _annotate_exam_dicts_for_replay(replay_exam_dicts)
    exam_dicts_for_parsing = copy.deepcopy(replay_exam_dicts)
  else:
    exam_dicts_for_parsing = raw_exam_dicts

  quizzes = Quiz.from_exam_dicts(exam_dicts_for_parsing, source_path=path_to_quiz_yaml)

  if body_length is not None or explanation_length is not None or canvas_suppress_parts:
    for quiz in quizzes:
      for question_or_group in quiz.questions:
        questions = (
          question_or_group.questions
          if isinstance(question_or_group, QuestionGroup)
          else [question_or_group]
        )
        for question in questions:
          if body_length is not None:
            question.extra_attrs["body_length"] = body_length
          if explanation_length is not None:
            question.extra_attrs["explanation_length"] = explanation_length
          if canvas_suppress_parts:
            question.extra_attrs["canvas_suppress_parts"] = set(canvas_suppress_parts)
    log.info(
      "Applying Canvas diagnostic overrides to all questions "
      "(body_length=%s, explanation_length=%s, suppress=%s).",
      body_length,
      explanation_length,
      ",".join(sorted(canvas_suppress_parts or ())) or "none",
    )

  if iframe_variations > 0:
    if not iframe_output_dir:
      raise QuizGenError("--iframe-output-dir is required when --iframe-variations is used.")
    try:
      written = export_iframe_variants(
        quizzes,
        variations=iframe_variations,
        output_dir=iframe_output_dir,
        base_seed=base_seed,
      )
    except ValueError as exc:
      raise QuizGenError(str(exc)) from exc
    log.info("Wrote %d iframe YAML variants to %s", len(written), iframe_output_dir)

  if qti_variations > 0:
    from QuizGenerator.qti_export import (
      QtiExportError,
      QtiUploadError,
      export_qti_package,
      upload_qti_package,
    )

    for quiz in quizzes:
      output_name = f"{sanitize_filename(quiz.name) or 'quiz'}-canvas-qti.zip"
      try:
        package = export_qti_package(
          quiz,
          variations=qti_variations,
          output_path=Path("out") / output_name,
          base_seed=base_seed,
          date_stamp=date_stamp,
          group_variations=qti_group_variations,
          pick_count=qti_pick_count,
        )
      except QtiExportError as exc:
        raise QuizGenError(str(exc)) from exc
      log.info("Wrote Canvas QTI package to %s", package)
      if qti_group_variations:
        log.info(
          "Grouped QTI: %s groups × %s picks = %s questions per attempt, %s points total.",
          len(quiz.questions),
          qti_pick_count,
          len(quiz.questions) * qti_pick_count,
          sum(question.points_value for question in quiz.questions) * qti_pick_count,
        )
      if qti_upload:
        try:
          canvas_interface = CanvasInterface(prod=use_prod, env_path=env_path)
          canvas_course = canvas_interface.get_course(course_id=course_id)
          upload_qti_package(canvas_course.course, package)
        except QtiUploadError as exc:
          raise QuizGenError(f"Canvas QTI upload failed: {exc}") from exc
        log.info("Uploaded Canvas QTI package to course %s", course_id)
  elif qti_upload:
    raise QuizGenError("--qti-upload requires --qti-variations at least 1.")

  # Handle Canvas uploads with shared assignment group
  if num_canvas > 0:
    canvas_interface = CanvasInterface(prod=use_prod, env_path=env_path)
    canvas_course = canvas_interface.get_course(course_id=course_id)
    question_banks = None
    if canvas_banks:
      from QuizGenerator.question_banks import QuestionBanks
      question_banks = QuestionBanks(canvas_course.course, size=bank_size)

    # Create assignment group once, with delete flag if specified
    assignment_group = canvas_course.create_assignment_group(
      name="dev",
      delete_existing=delete_assignment_group
    )

    log.info(f"Using assignment group '{assignment_group.name}' for all quizzes")

  copy_count = max(num_pdfs, num_htmls)
  generated_html_paths: list[str] = []

  for quiz_index, quiz in enumerate(quizzes):
    if replay_exam_dicts is not None:
      # Positions from previous runs must never masquerade as this run's output.
      replay_exam_dicts[quiz_index].pop("scan_layout", None)
      for entry in _iter_question_entries(replay_exam_dicts[quiz_index]):
        entry.pop("scan_layout", None)

    for i in range(copy_count):
      log.debug(f"Generating copy {i+1}/{copy_count}")
      # If base_seed is provided, use it with an offset for each copy.
      # Otherwise generate a random seed for this copy.
      if base_seed is not None:
        pdf_seed = base_seed + (i * 1000)  # Large gap to avoid overlap with rng_seed_offset
      else:
        pdf_seed = random.randint(0, 1_000_000)

      log.info(f"Generating copy {i+1} with seed: {pdf_seed}")

      quiz_kwargs = {
        "rng_seed": pdf_seed,
        "use_typst_measurement": use_typst_measurement,
        "consistent_pages": consistent_pages,
      }
      if max_backoff_attempts is not None:
        quiz_kwargs["max_backoff_attempts"] = max_backoff_attempts
      if consistent_pages:
        quiz_kwargs["layout_samples"] = layout_samples
        quiz_kwargs["layout_safety_factor"] = layout_safety_factor

      quiz_doc = quiz.get_quiz(**quiz_kwargs, optimize_layout=optimize_layout)

      if i < num_pdfs:
        if use_typst:
          typst_text = quiz_doc.render(
            "typst",
            embed_images_typst=embed_images_typst,
            show_pdf_aids=show_pdf_aids
          )
          layout = {}
          if not generate_typst(typst_text, remove_previous=(i == 0), name_prefix=quiz.name,
                                layout_output=layout):
            raise QuizGenError("PDF generation failed (Typst).")
          from QuizGenerator.generation.scan_layout import attach_shared_scan_layout
          try:
            attach_shared_scan_layout(
              list(_iter_question_entries(replay_exam_dicts[quiz_index])), layout,
            )
          except ValueError as exc:
            raise QuizGenError(str(exc)) from exc
        else:
          latex_text = quiz_doc.render_latex()
          if not generate_latex(latex_text, remove_previous=(i == 0), name_prefix=quiz.name):
            raise QuizGenError("PDF generation failed (LaTeX).")

      if i < num_htmls:
        review_html = render_review_html_document(
          quiz_doc,
          copy_index=i + 1,
          total_copies=num_htmls if num_htmls > 0 else None,
        )
        html_name = f"{sanitize_filename(quiz.name) or 'quiz'}-review-{i + 1:02d}"
        html_path = generate_review_html(
          review_html,
          output_name=html_name,
          remove_previous=(i == 0 and num_pdfs == 0),
        )
        generated_html_paths.append(html_path)
        log.info(f"Wrote review HTML to {html_path}")

    if num_canvas > 0:
      upload_kwargs = {
        "title": quiz.name,
        "is_practice": quiz.practice,
        "assignment_group": assignment_group,
        "optimize_layout": optimize_layout,
        "max_backoff_attempts": max_backoff_attempts,
        "quiet": quiet,
      }
      if canvas_upload_workers is not None:
        upload_kwargs["canvas_upload_workers"] = canvas_upload_workers
      if canvas_banks:
        upload_kwargs["question_banks"] = question_banks
      from QuizGenerator.qti_export import QtiExportError, QtiUploadError
      try:
        upload_quiz_to_canvas(canvas_course, quiz, num_canvas, **upload_kwargs)
      except (QtiExportError, QtiUploadError) as exc:
        raise QuizGenError(f"Canvas question bank upload failed: {exc}") from exc
    
    quiz.describe()

  if replay_exam_dicts is not None:
    os.makedirs('out', exist_ok=True)
    replay_path = _replay_yaml_path(path_to_quiz_yaml)
    with open(replay_path, "w", encoding="utf-8") as handle:
      yaml.safe_dump_all(replay_exam_dicts, handle, sort_keys=False)
    _log_replay_yaml_notification(replay_path, sample_num_outputs=max(1, num_pdfs, num_htmls))
    pdf_paths = _collect_recent_pdfs(start_time)
    bundle_path = _bundle_outputs(
      replay_path,
      bundle_label=os.path.splitext(os.path.basename(path_to_quiz_yaml))[0],
      pdf_paths=pdf_paths,
      html_paths=generated_html_paths,
    )
    if bundle_path:
      log.info(f"Wrote output bundle to {bundle_path}")

def main() -> None:
  """Run the Typer CLI entrypoint."""
  from QuizGenerator.typer_cli import main as typer_main

  argv = sys.argv
  if len(argv) >= 3 and argv[1] == "generate":
    next_command = argv[2]
    if next_command in {"generate", "practice", "import-canvas", "test", "deps", "tags"}:
      sys.argv = [argv[0], *argv[2:]]

  typer_main()


if __name__ == "__main__":
  main()
