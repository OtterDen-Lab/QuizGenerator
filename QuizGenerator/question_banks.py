"""Versioned, course-local Classic Quiz banks for default premade questions."""
from __future__ import annotations

import hashlib
import logging
import tempfile
from importlib.metadata import version
from pathlib import Path

from canvasapi.util import combine_kwargs

from QuizGenerator.generation.question import QuestionGroup, QuestionRegistry
from QuizGenerator.generation.quiz import Quiz
from QuizGenerator.qti_export import (
  QtiUploadError,
  export_qti_package,
  upload_qti_package,
)

log = logging.getLogger(__name__)

# Only presentation and classification options can share a default bank.
_PRESENTATION_OPTIONS = {
  "name", "points_value", "points", "class", "topic", "tags", "spacing",
  "questions_per_page", "extra_pages", "show_pdf_aids",
  "rng_seed_offset",
}


def bank_class_name(question) -> str | None:
  options = getattr(question, "registry_options", None)
  if options is None or isinstance(question, QuestionGroup):
    return None
  if not type(question).__module__.startswith("QuizGenerator.generation.premade_questions."):
    return None
  if options.get("kwargs") or set(options) - _PRESENTATION_OPTIONS - {"kwargs"}:
    return None
  if options.get("rng_seed_offset", 0) != 0:
    return None
  # Runtime diagnostic overrides must never be hidden by a bank reference.
  if any(key in question.extra_attrs for key in (
    "body_length", "explanation_length", "canvas_suppress_parts",
  )):
    return None
  return question.registered_name


class QuestionBanks:
  def __init__(self, course, *, size: int = 100):
    if size < 1:
      raise ValueError("Bank size must be at least 1")
    self.course = course
    self.size = size
    self.version = version("QuizGenerator")
    self._banks = None

  def _list(self):
    banks = []
    page = 1
    while True:
      batch = self.course._requester.request(
        "GET", "question_banks",
        _kwargs=combine_kwargs(context_type="Course", context_id=self.course.id,
                               include_question_count=True, per_page=100, page=page),
      ).json()
      banks.extend(bank for bank in batch if bank.get("workflow_state") == "active")
      if len(batch) < 100:
        return banks
      page += 1

  def ensure(self, question) -> int | None:
    registered_name = bank_class_name(question)
    if registered_name is None:
      return None
    title = f"{self.version} : {registered_name}"
    if self._banks is None:
      self._banks = self._list()
    matching = [bank for bank in self._banks if bank["title"] == title]
    sufficient = [bank for bank in matching if bank.get("assessment_question_count", 0) >= self.size]
    if sufficient:
      bank = max(sufficient, key=lambda bank: bank["assessment_question_count"])
      log.info("Reusing question bank %s (%s questions)", title, bank["assessment_question_count"])
      return bank["id"]
    if len(matching) > 1:
      raise QtiUploadError(f"Multiple undersized banks named {title!r}; resolve duplicates before importing")
    existing = matching[0] if matching else None
    count = existing.get("assessment_question_count", 0) if existing else 0
    settings = {"question_bank_id": existing["id"]} if existing else {"question_bank_name": title}
    default_question = QuestionRegistry.create(registered_name, name=registered_name, points_value=1)
    bank_quiz = Quiz(title, [default_question], practice=False)
    log.info("Preparing question bank %s (%s additional candidates)", title, self.size - count)
    with tempfile.TemporaryDirectory(prefix="quizgen-bank-") as temporary:
      package = export_qti_package(
        bank_quiz, variations=self.size - count, base_seed=count,
        output_path=Path(temporary) / "bank.zip", bank_only=True,
        bank_title=title,
        # AssessmentQuestionImporter maps this alias to question_bank_id.
        # Match CC::CCHelper.create_key(title, "assessment_question_bank").
        bank_migration_id=(
          "i" + hashlib.md5(("assessment_question_bank" + title).encode()).hexdigest()
          if existing else None
        ),
      )
      upload_qti_package(self.course, package, settings=settings)
    self._banks = self._list()
    sufficient = [bank for bank in self._banks if bank["title"] == title
                  and bank.get("assessment_question_count", 0) >= self.size
                  and (existing is None or bank["id"] == existing["id"])]
    if len(sufficient) != 1:
      observed = [f"id={bank['id']}: {bank.get('assessment_question_count', 'unknown')} questions"
                  for bank in self._banks if bank["title"] == title]
      raise QtiUploadError(
        f"Import did not produce one verified bank {title!r} with at least {self.size} questions. "
        f"Observed: {', '.join(observed) or 'no matching banks'}"
      )
    return sufficient[0]["id"]


def prepare_question_banks(path, course, *, size: int = 100) -> None:
  """Prepare default banks required by a YAML definition, without creating quizzes."""
  banks = QuestionBanks(course, size=size)
  for quiz in Quiz.from_yaml(path):
    for source in quiz.questions:
      questions = source.questions if isinstance(source, QuestionGroup) else [source]
      for question in questions:
        if banks.ensure(question) is None:
          log.info("Skipping customized or patchwork question %s", question.name)
